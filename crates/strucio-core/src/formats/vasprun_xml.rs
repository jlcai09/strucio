//! Streaming VASP `vasprun.xml` reader built on `quick-xml`.
//!
//! Extracts atomic species from `<atominfo>` and ionic steps from `<calculation>`
//! blocks (`basis` lattice vectors, fractional `positions`, `forces`, Voigt `stress`
//! converted from kbar to eV/Å³, `e_fr_energy`, and `e_0_energy`).

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::metrics::fractional_to_cartesian;
use crate::model::{FormatKind, Frame, MetaValue};

/// Exact ASE factor: `-1e-1 * ase.units.GPa` converting kbar -> eV/Å³.
const VASP_KBAR_TO_EV_A3: f64 = -1.0e-1 * 0.006241509125883258;

/// Read-only reader for VASP `vasprun.xml` files.
#[derive(Debug, Clone)]
pub struct VasprunXmlReader {
    path: PathBuf,
    frames: Vec<Frame>,
}

fn parse_row_floats(text: &str) -> Vec<f64> {
    text.split_whitespace()
        .filter_map(|t| parse_f64_bytes(t.as_bytes()))
        .collect()
}

fn stress_matrix_to_voigt(m: &[f64]) -> Option<[f64; 6]> {
    if m.len() != 9 || m.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // 3x3 stress tensor -> ASE Voigt [xx, yy, zz, yz, xz, xy]
    Some([
        m[0] * VASP_KBAR_TO_EV_A3,
        m[4] * VASP_KBAR_TO_EV_A3,
        m[8] * VASP_KBAR_TO_EV_A3,
        0.5 * (m[5] + m[7]) * VASP_KBAR_TO_EV_A3,
        0.5 * (m[2] + m[6]) * VASP_KBAR_TO_EV_A3,
        0.5 * (m[1] + m[3]) * VASP_KBAR_TO_EV_A3,
    ])
}

impl VasprunXmlReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let br = BufReader::with_capacity(256 * 1024, file);
        let mut reader = XmlReader::from_reader(br);
        reader.config_mut().trim_text(true);

        let mut buf = Vec::new();
        let mut numbers: Vec<i32> = Vec::new();
        let mut frames: Vec<Frame> = Vec::new();

        // State flags.
        let mut in_atominfo_atoms = false;
        let mut in_atominfo_set = false;
        let mut rc_col = 0usize;
        let mut in_calculation = false;
        let mut in_structure = false;
        let mut in_crystal = false;
        let mut cur_varray = "";
        let mut cur_energy_name = "";
        let mut cur_text = String::new();
        let mut collect_text = false;

        let mut calc_cell: Option<[f64; 9]> = None;
        let mut calc_frac: Vec<f64> = Vec::new();
        let mut calc_forces: Vec<f64> = Vec::new();
        let mut calc_stress: Vec<f64> = Vec::new();
        let mut calc_free_e: Option<f64> = None;
        let mut calc_e0: Option<f64> = None;

        let get_attr = |e: &quick_xml::events::BytesStart<'_>, name: &str| -> Option<String> {
            e.attributes()
                .filter_map(|a| a.ok())
                .find(|a| a.key.as_ref() == name)
                .and_then(|a| a.normalized_value(quick_xml::XmlVersion::Explicit1_0).ok())
                .map(|c| c.into_owned())
        };

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => {
                    let tag = e.name();
                    match tag.as_ref() {
                        "array" if get_attr(&e, "name").as_deref() == Some("atoms") => {
                            in_atominfo_atoms = true;
                        }
                        "set" if in_atominfo_atoms => {
                            in_atominfo_set = true;
                        }
                        "rc" if in_atominfo_set => {
                            rc_col = 0;
                        }
                        "c" if in_atominfo_set => {
                            cur_text.clear();
                            collect_text = true;
                        }
                        "calculation" => {
                            in_calculation = true;
                            calc_cell = None;
                            calc_frac.clear();
                            calc_forces.clear();
                            calc_stress.clear();
                            calc_free_e = None;
                            calc_e0 = None;
                        }
                        "structure" if in_calculation => {
                            in_structure = true;
                        }
                        "crystal" if in_structure => {
                            in_crystal = true;
                        }
                        "varray" if in_calculation => {
                            let n = get_attr(&e, "name").unwrap_or_default();
                            cur_varray = match (in_crystal, in_structure, n.as_str()) {
                                (true, true, "basis") => "basis",
                                (false, true, "positions") => "positions",
                                (false, false, "forces") => "forces",
                                (false, false, "stress") => "stress",
                                _ => "",
                            };
                        }
                        "v" if !cur_varray.is_empty() => {
                            cur_text.clear();
                            collect_text = true;
                        }
                        "i" if in_calculation => {
                            let n = get_attr(&e, "name").unwrap_or_default();
                            cur_energy_name = match n.as_str() {
                                "e_fr_energy" => "e_fr_energy",
                                "e_0_energy" => "e_0_energy",
                                _ => "",
                            };
                            if !cur_energy_name.is_empty() {
                                cur_text.clear();
                                collect_text = true;
                            }
                        }
                        _ => {}
                    }
                }
                Ok(Event::Text(t)) if collect_text => {
                    cur_text.push_str(t.as_ref());
                }
                Ok(Event::End(e)) => {
                    let tag = e.name();
                    match tag.as_ref() {
                        "c" if in_atominfo_set && collect_text => {
                            if rc_col == 0 {
                                let sym = cur_text.trim();
                                let z = number_for_bytes(sym.as_bytes()).ok_or_else(|| {
                                    StrucioError::parse(
                                        "vasprun-xml",
                                        "atominfo",
                                        format!("unknown element '{sym}'"),
                                    )
                                })?;
                                numbers.push(z);
                            }
                            rc_col += 1;
                            collect_text = false;
                        }
                        "set" if in_atominfo_set => {
                            in_atominfo_set = false;
                        }
                        "array" if in_atominfo_atoms => {
                            in_atominfo_atoms = false;
                        }
                        "v" if !cur_varray.is_empty() && collect_text => {
                            let vals = parse_row_floats(&cur_text);
                            match cur_varray {
                                "basis" if vals.len() == 3 => {
                                    calc_frac.extend_from_slice(&vals);
                                    if calc_frac.len() == 9 {
                                        let mut c = [0.0_f64; 9];
                                        c.copy_from_slice(&calc_frac);
                                        calc_cell = Some(c);
                                        calc_frac.clear();
                                    }
                                }
                                "positions" if vals.len() == 3 => {
                                    calc_frac.extend_from_slice(&vals);
                                }
                                "forces" if vals.len() == 3 => {
                                    calc_forces.extend_from_slice(&vals);
                                }
                                "stress" if vals.len() == 3 => {
                                    calc_stress.extend_from_slice(&vals);
                                }
                                _ => {}
                            }
                            collect_text = false;
                        }
                        "varray" => {
                            if cur_varray == "basis" {
                                calc_frac.clear();
                            }
                            cur_varray = "";
                        }
                        "i" if !cur_energy_name.is_empty() && collect_text => {
                            if let Some(v) = parse_f64_bytes(cur_text.trim().as_bytes())
                                && v.is_finite()
                            {
                                match cur_energy_name {
                                    "e_fr_energy" => calc_free_e = Some(v),
                                    "e_0_energy" => calc_e0 = Some(v),
                                    _ => {}
                                }
                            }
                            cur_energy_name = "";
                            collect_text = false;
                        }
                        "crystal" => in_crystal = false,
                        "structure" => in_structure = false,
                        "calculation" => {
                            if !numbers.is_empty()
                                && let Some(cell) = calc_cell
                                && calc_frac.len() == numbers.len() * 3
                            {
                                let pos = fractional_to_cartesian(&calc_frac, &cell);
                                let mut frame = Frame::new(numbers.clone(), pos)?;
                                frame.cell = Some(cell);
                                frame.pbc = [true, true, true];
                                if calc_forces.len() == numbers.len() * 3 {
                                    frame.forces = Some(std::mem::take(&mut calc_forces));
                                }
                                if let Some(s) = stress_matrix_to_voigt(&calc_stress) {
                                    frame.stress = Some(s);
                                }
                                frame.free_energy = calc_free_e;
                                frame.energy = calc_e0.or(calc_free_e);
                                frame.info.insert(
                                    "step".to_string(),
                                    MetaValue::Int(frames.len() as i64),
                                );
                                frames.push(frame);
                            }
                            in_calculation = false;
                        }
                        _ => {}
                    }
                }
                Ok(Event::Eof) => break,
                Err(_) => {
                    // Truncated/in-progress vasprun.xml: stop gracefully if we have valid steps.
                    break;
                }
                _ => {}
            }
            buf.clear();
        }

        if frames.is_empty() {
            return Err(StrucioError::parse(
                "vasprun-xml",
                "0",
                "no complete calculation blocks found in vasprun.xml",
            ));
        }
        Ok(Self { path, frames })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::VasprunXml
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_vasprun_xml_calculation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vasprun.xml");
        std::fs::write(
            &path,
            r#"<?xml version="1.0" encoding="ISO-8859-1"?>
<modeling>
  <atominfo>
    <array name="atoms">
      <set>
        <rc><c>O</c><c>1</c></rc>
        <rc><c>H</c><c>2</c></rc>
      </set>
    </array>
  </atominfo>
  <calculation>
    <structure>
      <crystal>
        <varray name="basis">
          <v>5.0 0.0 0.0</v>
          <v>0.0 5.0 0.0</v>
          <v>0.0 0.0 5.0</v>
        </varray>
      </crystal>
      <varray name="positions">
        <v>0.0 0.0 0.0</v>
        <v>0.2 0.0 0.0</v>
      </varray>
    </structure>
    <varray name="forces">
      <v>0.1 0.0 0.0</v>
      <v>-0.1 0.0 0.0</v>
    </varray>
    <varray name="stress">
      <v>10.0 0.0 0.0</v>
      <v>0.0 20.0 0.0</v>
      <v>0.0 0.0 30.0</v>
    </varray>
    <energy>
      <i name="e_fr_energy">-7.5</i>
      <i name="e_0_energy">-7.4</i>
    </energy>
  </calculation>
</modeling>"#,
        )
        .unwrap();
        let r = VasprunXmlReader::open(&path).unwrap();
        assert_eq!(r.len(), 1);
        let f = r.read_frame(0).unwrap();
        assert_eq!(f.numbers, vec![8, 1]);
        assert!((f.positions[3] - 1.0).abs() < 1e-12);
        assert!((f.energy.unwrap() - (-7.4)).abs() < 1e-12);
        assert!((f.free_energy.unwrap() - (-7.5)).abs() < 1e-12);
        assert!((f.fmax(true).unwrap() - 0.1).abs() < 1e-12);
        assert!(f.stress.is_some());
    }
}
