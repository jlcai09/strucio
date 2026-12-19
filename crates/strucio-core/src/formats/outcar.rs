//! VASP `OUTCAR` ionic-step trajectory reader.
//!
//! Extracts atomic species (from `TITEL`/`VRHFIN` + `ions per type =`), lattice vectors
//! (`direct lattice vectors`), Cartesian positions & forces (`POSITION  TOTAL-FORCE`),
//! `free_energy` (`free  energy   TOTEN  =`), `energy` (`energy(sigma->0) =`),
//! Voigt stress in eV/Å³ (`in kB`, matching ASE's sign and ordering), and optional
//! per-atom `magmoms` (`magnetization (x)`). Tolerates in-progress/truncated trailing steps.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::model::{FormatKind, Frame, MetaValue};

/// Exact ASE factor: `-1e-1 * ase.units.GPa` converting VASP kB -> eV/Å³.
const VASP_KB_TO_EV_A3: f64 = -1.0e-1 * 0.006241509125883258;

/// Read-only reader for VASP `OUTCAR` ionic trajectories.
#[derive(Debug, Clone)]
pub struct OutcarReader {
    path: PathBuf,
    frames: Vec<Frame>,
}

fn parse_element_from_potcar_token(tok: &str) -> Option<i32> {
    let base = tok
        .trim()
        .trim_end_matches(':')
        .split(['_', '.', '/'])
        .next()?;
    let letters: String = base.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    if letters.is_empty() {
        return None;
    }
    number_for_bytes(letters.as_bytes())
}

fn build_numbers(species: &[i32], counts: &[usize]) -> Result<Vec<i32>> {
    if species.is_empty() || species.len() != counts.len() {
        return Err(StrucioError::parse(
            "outcar",
            "header",
            format!(
                "mismatch between POTCAR species ({}) and 'ions per type' ({})",
                species.len(),
                counts.len()
            ),
        ));
    }
    let mut numbers = Vec::new();
    for (&z, &c) in species.iter().zip(counts.iter()) {
        if numbers.len().saturating_add(c) > 10_000_000 {
            return Err(StrucioError::parse(
                "outcar",
                "header",
                "total atom count exceeds safety limit",
            ));
        }
        numbers.extend(std::iter::repeat_n(z, c));
    }
    Ok(numbers)
}

fn parse_outcar_stress(line: &str) -> Option<[f64; 6]> {
    let after = line.split_once("in kB")?.1;
    let vals: Vec<f64> = after
        .split_whitespace()
        .take(6)
        .filter_map(|t| parse_f64_bytes(t.as_bytes()))
        .collect();
    if vals.len() != 6 || vals.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // VASP order: [xx, yy, zz, xy, yz, zx] -> ASE Voigt: [xx, yy, zz, yz, xz, xy]
    Some([
        vals[0] * VASP_KB_TO_EV_A3,
        vals[1] * VASP_KB_TO_EV_A3,
        vals[2] * VASP_KB_TO_EV_A3,
        vals[4] * VASP_KB_TO_EV_A3,
        vals[5] * VASP_KB_TO_EV_A3,
        vals[3] * VASP_KB_TO_EV_A3,
    ])
}

fn parse_last_float_before_ev(line: &str) -> Option<f64> {
    if let Some((_, rhs)) = line.rsplit_once('=') {
        let tok = rhs.split_whitespace().next()?;
        let v = parse_f64_bytes(tok.as_bytes())?;
        if v.is_finite() {
            return Some(v);
        }
    }
    None
}

fn finalize_step(
    numbers: &[i32],
    cell: Option<[f64; 9]>,
    positions: Vec<f64>,
    forces: Vec<f64>,
    free_energy: Option<f64>,
    energy: Option<f64>,
    stress: Option<[f64; 6]>,
    magmoms: Option<Vec<f64>>,
    step_idx: usize,
) -> Result<Frame> {
    let mut frame = Frame::new(numbers.to_vec(), positions)?;
    frame.cell = cell;
    frame.pbc = [cell.is_some(); 3];
    if forces.len() == numbers.len() * 3 {
        frame.forces = Some(forces);
    }
    frame.free_energy = free_energy;
    frame.energy = energy.or(free_energy);
    frame.stress = stress;
    if let Some(m) = magmoms
        && m.len() == numbers.len()
    {
        frame.magmoms = Some(m);
    }
    frame
        .info
        .insert("step".to_string(), MetaValue::Int(step_idx as i64));
    Ok(frame)
}

impl OutcarReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut line = String::new();

        let mut vrhfin_species: Vec<i32> = Vec::new();
        let mut titel_species: Vec<i32> = Vec::new();
        let mut ions_per_type: Vec<usize>;
        let mut numbers: Option<Vec<i32>> = None;

        // Per-ionic-step accumulators.
        let mut pending_cell: Option<[f64; 9]> = None;
        let mut pending_stress: Option<[f64; 6]> = None;
        let mut pending_magmoms: Option<Vec<f64>> = None;
        let mut pending_pos: Vec<f64> = Vec::new();
        let mut pending_forces: Vec<f64> = Vec::new();
        let mut pending_free_energy: Option<f64> = None;
        let mut pending_energy: Option<f64> = None;
        let mut has_step_data = false;

        let mut frames: Vec<Frame> = Vec::new();

        let flush_step = |frames: &mut Vec<Frame>,
                          numbers: &Option<Vec<i32>>,
                          cell: &mut Option<[f64; 9]>,
                          pos: &mut Vec<f64>,
                          forces: &mut Vec<f64>,
                          free_energy: &mut Option<f64>,
                          energy: &mut Option<f64>,
                          stress: &mut Option<[f64; 6]>,
                          magmoms: &mut Option<Vec<f64>>,
                          has_step_data: &mut bool|
         -> Result<()> {
            if !*has_step_data {
                return Ok(());
            }
            if let Some(nums) = numbers.as_ref()
                && pos.len() == nums.len() * 3
            {
                let f = finalize_step(
                    nums,
                    *cell,
                    std::mem::take(pos),
                    std::mem::take(forces),
                    free_energy.take(),
                    energy.take(),
                    stress.take(),
                    magmoms.take(),
                    frames.len(),
                )?;
                frames.push(f);
            } else {
                pos.clear();
                forces.clear();
                *free_energy = None;
                *energy = None;
                *stress = None;
                *magmoms = None;
            }
            *has_step_data = false;
            Ok(())
        };

        loop {
            line.clear();
            let n = br
                .read_line(&mut line)
                .map_err(|e| StrucioError::io(&path, e))?;
            if n == 0 {
                break;
            }

            if line.contains("VRHFIN") {
                if let Some((_, rhs)) = line.split_once('=')
                    && let Some(z) = parse_element_from_potcar_token(rhs)
                {
                    vrhfin_species.push(z);
                }
            } else if line.contains("TITEL") && line.contains('=') {
                if let Some((_, rhs)) = line.split_once('=') {
                    let toks: Vec<&str> = rhs.split_whitespace().collect();
                    // Typical: `TITEL  = PAW_PBE Fe 06Sep2000`
                    if let Some(sym_tok) = toks.get(1)
                        && let Some(z) = parse_element_from_potcar_token(sym_tok)
                    {
                        titel_species.push(z);
                    }
                }
            } else if line.contains("ions per type") && line.contains('=') {
                if let Some((_, rhs)) = line.split_once('=') {
                    let parsed: Vec<usize> = rhs
                        .split_whitespace()
                        .filter_map(|t| t.parse::<usize>().ok())
                        .collect();
                    if !parsed.is_empty() {
                        ions_per_type = parsed;
                        let sp = if vrhfin_species.len() == ions_per_type.len() {
                            &vrhfin_species
                        } else if titel_species.len() == ions_per_type.len() {
                            &titel_species
                        } else {
                            &vrhfin_species
                        };
                        if sp.len() == ions_per_type.len() {
                            numbers = Some(build_numbers(sp, &ions_per_type)?);
                        }
                    }
                }
            } else if line.contains("direct lattice vectors") {
                let mut cell = [0.0_f64; 9];
                let mut ok = true;
                for row in 0..3 {
                    line.clear();
                    if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                        ok = false;
                        break;
                    }
                    let toks: Vec<&str> = line.split_whitespace().collect();
                    if toks.len() < 3 {
                        ok = false;
                        break;
                    }
                    for col in 0..3 {
                        match parse_f64_bytes(toks[col].as_bytes()) {
                            Some(v) if v.is_finite() => cell[row * 3 + col] = v,
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok {
                    pending_cell = Some(cell);
                }
            } else if line.contains("in kB") {
                if let Some(s) = parse_outcar_stress(&line) {
                    pending_stress = Some(s);
                }
            } else if line.trim_start().starts_with("magnetization (x)") {
                if let Some(nums) = numbers.as_ref() {
                    // Skip header lines until `---`
                    let mut saw_rule = false;
                    let mut mags = Vec::with_capacity(nums.len());
                    for _ in 0..6 {
                        line.clear();
                        if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                            break;
                        }
                        if line.trim_start().starts_with("---") {
                            saw_rule = true;
                            break;
                        }
                    }
                    if saw_rule {
                        let mut ok = true;
                        for _ in 0..nums.len() {
                            line.clear();
                            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                                ok = false;
                                break;
                            }
                            let toks: Vec<&str> = line.split_whitespace().collect();
                            if toks.len() < 2 {
                                ok = false;
                                break;
                            }
                            match parse_f64_bytes(toks.last().unwrap().as_bytes()) {
                                Some(v) if v.is_finite() => mags.push(v),
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok && mags.len() == nums.len() {
                            pending_magmoms = Some(mags);
                        }
                    }
                }
            } else if line.contains("POSITION") && line.contains("TOTAL-FORCE") {
                // Flush any previous complete step whose energy arrived earlier? Usually energy comes AFTER forces,
                // so a new POSITION block means we should flush any un-flushed previous step first.
                flush_step(
                    &mut frames,
                    &numbers,
                    &mut pending_cell,
                    &mut pending_pos,
                    &mut pending_forces,
                    &mut pending_free_energy,
                    &mut pending_energy,
                    &mut pending_stress,
                    &mut pending_magmoms,
                    &mut has_step_data,
                )?;
                if let Some(nums) = numbers.as_ref() {
                    // Skip separator `----`
                    line.clear();
                    if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                        break;
                    }
                    let mut pos = Vec::with_capacity(nums.len() * 3);
                    let mut frc = Vec::with_capacity(nums.len() * 3);
                    let mut ok = true;
                    for _ in 0..nums.len() {
                        line.clear();
                        if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                            ok = false;
                            break;
                        }
                        let toks: Vec<&str> = line.split_whitespace().collect();
                        if toks.len() < 6 {
                            ok = false;
                            break;
                        }
                        for k in 0..3 {
                            match parse_f64_bytes(toks[k].as_bytes()) {
                                Some(v) if v.is_finite() => pos.push(v),
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        for k in 3..6 {
                            match parse_f64_bytes(toks[k].as_bytes()) {
                                Some(v) if v.is_finite() => frc.push(v),
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok && pos.len() == nums.len() * 3 {
                        pending_pos = pos;
                        pending_forces = frc;
                        has_step_data = true;
                    }
                }
            } else if line.contains("free  energy   TOTEN") {
                if let Some(e) = parse_last_float_before_ev(&line) {
                    pending_free_energy = Some(e);
                }
            } else if line.contains("energy(sigma->0)") {
                if let Some(e) = parse_last_float_before_ev(&line) {
                    pending_energy = Some(e);
                    // End of ionic step in standard VASP OUTCAR output.
                    flush_step(
                        &mut frames,
                        &numbers,
                        &mut pending_cell,
                        &mut pending_pos,
                        &mut pending_forces,
                        &mut pending_free_energy,
                        &mut pending_energy,
                        &mut pending_stress,
                        &mut pending_magmoms,
                        &mut has_step_data,
                    )?;
                }
            }
        }

        // Flush final step if it had complete positions even without `energy(sigma->0)`.
        flush_step(
            &mut frames,
            &numbers,
            &mut pending_cell,
            &mut pending_pos,
            &mut pending_forces,
            &mut pending_free_energy,
            &mut pending_energy,
            &mut pending_stress,
            &mut pending_magmoms,
            &mut has_step_data,
        )?;

        if frames.is_empty() {
            return Err(StrucioError::parse(
                "outcar",
                "0",
                "no complete ionic steps found in OUTCAR",
            ));
        }

        Ok(Self { path, frames })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Outcar
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn read_frame(&self, index: usize) -> Result<Frame> {
        self.frames
            .get(index)
            .cloned()
            .ok_or(StrucioError::IndexOutOfBounds {
                index: index as i64,
                len: self.frames.len(),
            })
    }

    pub fn read_frames(&self) -> Result<Vec<Frame>> {
        Ok(self.frames.clone())
    }

    pub fn energies(&self) -> Vec<Option<f64>> {
        self.frames.iter().map(|f| f.energy).collect()
    }

    pub fn free_energies(&self) -> Vec<Option<f64>> {
        self.frames.iter().map(|f| f.free_energy).collect()
    }

    pub fn fmax_all(&self, exclude_fixed: bool) -> Vec<Option<f64>> {
        self.frames
            .iter()
            .map(|f| f.fmax(exclude_fixed))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_outcar_steps_with_stress_and_magmoms() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("OUTCAR");
        std::fs::write(
            &path,
            "\
   TITEL  = PAW_PBE Fe 06Sep2000
   TITEL  = PAW_PBE O 08Apr2002
   VRHFIN =Fe: d7 s1
   VRHFIN =O: s2p4
   ions per type =               1  1
      direct lattice vectors                 reciprocal lattice vectors
     4.000000000  0.000000000  0.000000000     0.250000000  0.000000000  0.000000000
     0.000000000  4.000000000  0.000000000     0.000000000  0.250000000  0.000000000
     0.000000000  0.000000000  4.000000000     0.000000000  0.000000000  0.250000000
  in kB       10.00000  20.00000  30.00000  40.00000  50.00000  60.00000
 magnetization (x)
# of ion       s       p       d       tot
----------------------------------------
    1        0.010   0.020   2.100   2.130
    2        0.000   0.100   0.000   0.100
--------------------------------------------------
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.100000      0.000000      0.000000
      2.00000      0.00000      0.00000        -0.100000      0.000000      0.000000
 -----------------------------------------------------------------------------------
  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -10.500000 eV
  energy  without entropy=      -10.400000  energy(sigma->0) =      -10.450000
",
        )
        .unwrap();
        let r = OutcarReader::open(&path).unwrap();
        assert_eq!(r.len(), 1);
        let f = r.read_frame(0).unwrap();
        assert_eq!(f.numbers, vec![26, 8]);
        assert!((f.free_energy.unwrap() - (-10.5)).abs() < 1e-12);
        assert!((f.energy.unwrap() - (-10.45)).abs() < 1e-12);
        assert!((f.fmax(true).unwrap() - 0.1).abs() < 1e-12);
        assert_eq!(f.magmoms.as_deref(), Some(&[2.13, 0.10][..]));
        let s = f.stress.unwrap();
        // ASE Voigt [xx, yy, zz, yz, xz, xy] <- VASP [10, 20, 30, 40(xy), 50(yz), 60(zx)]
        assert!((s[0] - 10.0 * VASP_KB_TO_EV_A3).abs() < 1e-12);
        assert!((s[3] - 50.0 * VASP_KB_TO_EV_A3).abs() < 1e-12);
        assert!((s[4] - 60.0 * VASP_KB_TO_EV_A3).abs() < 1e-12);
        assert!((s[5] - 40.0 * VASP_KB_TO_EV_A3).abs() < 1e-12);
    }
}
