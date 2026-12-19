//! LAMMPS text `dump` trajectory and `data` structure readers (read-only).
//!
//! - `LammpsDumpReader`: supports `ITEM: TIMESTEP`, `ITEM: NUMBER OF ATOMS`,
//!   `ITEM: BOX BOUNDS [pp/ff/...] [xy xz yz]`, and `ITEM: ATOMS ...` with
//!   `x/y/z`, `xs/ys/zs`, `xu/yu/zu`, `xsu/ysu/zsu`, `fx/fy/fz`, `vx/vy/vz`,
//!   `q`, `element`, `type`, and `id`-sorted atom ordering.
//! - `LammpsDataReader`: supports orthogonal and triclinic (`xy xz yz`) boxes,
//!   `Masses` (with inline `# Elem` comments or atomic-mass matching), and
//!   `Atoms` (`atomic`, `charge`, `full`, `molecular`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::elements::{number_for_bytes, standard_atomic_weight};
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::metrics::fractional_to_cartesian;
use crate::model::{FormatKind, Frame, MetaValue};

/// Best-effort atomic number lookup from standard atomic mass (within 0.65 amu).
fn element_from_mass(mass: f64) -> Option<i32> {
    if !mass.is_finite() || mass <= 0.0 {
        return None;
    }
    let mut best: Option<(i32, f64)> = None;
    for z in 1u8..=118 {
        let w = standard_atomic_weight(z);
        if w <= 0.0 {
            continue;
        }
        let d = (w - mass).abs();
        if best.is_none_or(|(_, bd)| d < bd) {
            best = Some((z as i32, d));
        }
    }
    best.and_then(|(z, d)| (d < 0.8).then_some(z))
}

fn build_lammps_box(
    bounds: [[f64; 2]; 3],
    tilts: [f64; 3],
    triclinic: bool,
) -> ([f64; 9], [f64; 3]) {
    let [xy, xz, yz] = if triclinic { tilts } else { [0.0; 3] };
    let xlo = bounds[0][0] - xy.min(0.0).min(xz).min(xy + xz);
    let xhi = bounds[0][1] - xy.max(0.0).max(xz).max(xy + xz);
    let ylo = bounds[1][0] - yz.min(0.0);
    let yhi = bounds[1][1] - yz.max(0.0);
    let zlo = bounds[2][0];
    let zhi = bounds[2][1];
    let cell = [
        xhi - xlo,
        0.0,
        0.0,
        xy,
        yhi - ylo,
        0.0,
        xz,
        yz,
        zhi - zlo,
    ];
    let origin = [xlo, ylo, zlo];
    (cell, origin)
}

/// Read-only reader for LAMMPS text `dump` files.
#[derive(Debug, Clone)]
pub struct LammpsDumpReader {
    path: PathBuf,
    frames: Vec<Frame>,
}

impl LammpsDumpReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut line = String::new();
        let mut frames = Vec::new();

        loop {
            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                break;
            }
            if !line.trim().starts_with("ITEM: TIMESTEP") {
                continue;
            }
            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                break;
            }
            let timestep: i64 = line.trim().parse().unwrap_or(0);

            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                break;
            }
            if !line.trim().starts_with("ITEM: NUMBER OF ATOMS") {
                return Err(StrucioError::parse("lammps-dump", "header", "expected ITEM: NUMBER OF ATOMS"));
            }
            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                break;
            }
            let natoms: usize = line.trim().parse().map_err(|_| {
                StrucioError::parse("lammps-dump", "header", format!("invalid atom count '{}'", line.trim()))
            })?;

            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                break;
            }
            let box_hdr = line.trim();
            if !box_hdr.starts_with("ITEM: BOX BOUNDS") {
                return Err(StrucioError::parse("lammps-dump", "header", "expected ITEM: BOX BOUNDS"));
            }
            let hdr_toks: Vec<&str> = box_hdr.split_whitespace().collect();
            let triclinic = hdr_toks.len() >= 6 && hdr_toks[3] == "xy" && hdr_toks[4] == "xz" && hdr_toks[5] == "yz";
            let pbc_start = if triclinic { 6 } else { 3 };
            let pbc = [
                hdr_toks.get(pbc_start).is_some_and(|s| s.starts_with('p')),
                hdr_toks.get(pbc_start + 1).is_some_and(|s| s.starts_with('p')),
                hdr_toks.get(pbc_start + 2).is_some_and(|s| s.starts_with('p')),
            ];

            let mut bounds = [[0.0_f64; 2]; 3];
            let mut tilts = [0.0_f64; 3];
            let mut ok_box = true;
            for ax in 0..3 {
                line.clear();
                if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                    ok_box = false;
                    break;
                }
                let t: Vec<f64> = line
                    .split_whitespace()
                    .filter_map(|s| parse_f64_bytes(s.as_bytes()))
                    .collect();
                if t.len() < 2 || (triclinic && t.len() < 3) {
                    return Err(StrucioError::parse("lammps-dump", "box", "malformed BOX BOUNDS line"));
                }
                bounds[ax] = [t[0], t[1]];
                if triclinic {
                    tilts[ax] = t[2];
                }
            }
            if !ok_box {
                break;
            }
            let (cell, origin) = build_lammps_box(bounds, tilts, triclinic);

            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                break;
            }
            let atoms_hdr = line.trim();
            if !atoms_hdr.starts_with("ITEM: ATOMS") {
                return Err(StrucioError::parse("lammps-dump", "header", "expected ITEM: ATOMS"));
            }
            let col_count = atoms_hdr["ITEM: ATOMS".len()..].split_whitespace().count();
            let cols: Vec<&str> = atoms_hdr["ITEM: ATOMS".len()..].split_whitespace().collect();
            let id_col = cols.iter().position(|&c| c == "id");
            let type_col = cols.iter().position(|&c| c == "type");
            let elem_col = cols.iter().position(|&c| c == "element");
            let q_col = cols.iter().position(|&c| c == "q");
            let fx_col = cols.iter().position(|&c| c == "fx");
            let fy_col = cols.iter().position(|&c| c == "fy");
            let fz_col = cols.iter().position(|&c| c == "fz");
            let vx_col = cols.iter().position(|&c| c == "vx");
            let vy_col = cols.iter().position(|&c| c == "vy");
            let vz_col = cols.iter().position(|&c| c == "vz");

            let (x_col, y_col, z_col, is_scaled) = if let (Some(x), Some(y), Some(z)) = (
                cols.iter().position(|&c| c == "x" || c == "xu"),
                cols.iter().position(|&c| c == "y" || c == "yu"),
                cols.iter().position(|&c| c == "z" || c == "zu"),
            ) {
                (x, y, z, false)
            } else if let (Some(x), Some(y), Some(z)) = (
                cols.iter().position(|&c| c == "xs" || c == "xsu"),
                cols.iter().position(|&c| c == "ys" || c == "ysu"),
                cols.iter().position(|&c| c == "zs" || c == "zsu"),
            ) {
                (x, y, z, true)
            } else {
                return Err(StrucioError::parse("lammps-dump", "atoms", "missing x/y/z or xs/ys/zs columns"));
            };

            struct Row {
                id: i64,
                z: i32,
                pos: [f64; 3],
                frc: Option<[f64; 3]>,
                vel: Option<[f64; 3]>,
                q: Option<f64>,
            }
            let mut rows = Vec::with_capacity(natoms);
            let mut complete = true;
            for i in 0..natoms {
                line.clear();
                if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                    complete = false;
                    break;
                }
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() < col_count {
                    complete = false;
                    break;
                }
                let id = id_col
                    .and_then(|c| toks[c].parse::<i64>().ok())
                    .unwrap_or(i as i64);
                let z = elem_col
                    .and_then(|c| number_for_bytes(toks[c].as_bytes()))
                    .or_else(|| type_col.and_then(|c| toks[c].parse::<i32>().ok()))
                    .unwrap_or(1);
                let x = parse_f64_bytes(toks[x_col].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("lammps-dump", "atoms", "invalid x")
                })?;
                let y = parse_f64_bytes(toks[y_col].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("lammps-dump", "atoms", "invalid y")
                })?;
                let zc = parse_f64_bytes(toks[z_col].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("lammps-dump", "atoms", "invalid z")
                })?;
                let frc = match (fx_col, fy_col, fz_col) {
                    (Some(a), Some(b), Some(c)) => Some([
                        parse_f64_bytes(toks[a].as_bytes()).unwrap_or(f64::NAN),
                        parse_f64_bytes(toks[b].as_bytes()).unwrap_or(f64::NAN),
                        parse_f64_bytes(toks[c].as_bytes()).unwrap_or(f64::NAN),
                    ]),
                    _ => None,
                };
                let vel = match (vx_col, vy_col, vz_col) {
                    (Some(a), Some(b), Some(c)) => Some([
                        parse_f64_bytes(toks[a].as_bytes()).unwrap_or(f64::NAN),
                        parse_f64_bytes(toks[b].as_bytes()).unwrap_or(f64::NAN),
                        parse_f64_bytes(toks[c].as_bytes()).unwrap_or(f64::NAN),
                    ]),
                    _ => None,
                };
                let q = q_col.and_then(|c| parse_f64_bytes(toks[c].as_bytes()));
                rows.push(Row { id, z, pos: [x, y, zc], frc, vel, q });
            }
            if !complete {
                break;
            }
            if id_col.is_some() {
                rows.sort_by_key(|r| r.id);
            }
            let numbers: Vec<i32> = rows.iter().map(|r| r.z).collect();
            let raw_pos: Vec<f64> = rows.iter().flat_map(|r| r.pos).collect();
            let positions = if is_scaled {
                fractional_to_cartesian(&raw_pos, &cell)
            } else {
                raw_pos
                    .chunks_exact(3)
                    .flat_map(|p| [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]])
                    .collect()
            };
            let mut frame = Frame::new(numbers, positions)?;
            frame.cell = Some(cell);
            frame.pbc = pbc;
            if fx_col.is_some() && fy_col.is_some() && fz_col.is_some() {
                frame.forces = Some(rows.iter().flat_map(|r| r.frc.unwrap()).collect());
            }
            if vx_col.is_some() && vy_col.is_some() && vz_col.is_some() {
                frame.velocities = Some(rows.iter().flat_map(|r| r.vel.unwrap()).collect());
            }
            if q_col.is_some() {
                frame.charges = Some(rows.iter().map(|r| r.q.unwrap_or(0.0)).collect());
            }
            frame
                .info
                .insert("timestep".to_string(), MetaValue::Int(timestep));
            frames.push(frame);
        }

        if frames.is_empty() {
            return Err(StrucioError::parse("lammps-dump", "0", "no complete frames found"));
        }
        Ok(Self { path, frames })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::LammpsDump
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

/// Read-only reader for LAMMPS `data` files.
#[derive(Debug, Clone)]
pub struct LammpsDataReader {
    path: PathBuf,
    frame: Frame,
}

impl LammpsDataReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let text = std::fs::read_to_string(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut xlo = 0.0_f64;
        let mut xhi = 0.0_f64;
        let mut ylo = 0.0_f64;
        let mut yhi = 0.0_f64;
        let mut zlo = 0.0_f64;
        let mut zhi = 0.0_f64;
        let mut xy = 0.0_f64;
        let mut xz = 0.0_f64;
        let mut yz = 0.0_f64;
        let mut has_box = false;

        let mut type_to_z: HashMap<i32, i32> = HashMap::new();
        let mut section = "";
        let mut atom_style = "";
        let mut atoms: Vec<(i64, i32, [f64; 3], Option<f64>)> = Vec::new();

        for raw_line in text.lines() {
            let (before_hash, comment) = raw_line.split_once('#').unwrap_or((raw_line, ""));
            let line = before_hash.trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with("Masses") {
                section = "Masses";
                continue;
            }
            if line.starts_with("Atoms") {
                section = "Atoms";
                atom_style = comment.trim();
                continue;
            }
            if line.starts_with("Velocities")
                || line.starts_with("Bonds")
                || line.starts_with("Angles")
                || line.starts_with("Dihedrals")
                || line.starts_with("Impropers")
                || line.starts_with("Pair Coeffs")
                || line.starts_with("Bond Coeffs")
            {
                section = "Other";
                continue;
            }

            if section.is_empty() {
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() >= 4 && toks[2] == "xlo" && toks[3] == "xhi" {
                    xlo = parse_f64_bytes(toks[0].as_bytes()).unwrap_or(0.0);
                    xhi = parse_f64_bytes(toks[1].as_bytes()).unwrap_or(0.0);
                    has_box = true;
                } else if toks.len() >= 4 && toks[2] == "ylo" && toks[3] == "yhi" {
                    ylo = parse_f64_bytes(toks[0].as_bytes()).unwrap_or(0.0);
                    yhi = parse_f64_bytes(toks[1].as_bytes()).unwrap_or(0.0);
                } else if toks.len() >= 4 && toks[2] == "zlo" && toks[3] == "zhi" {
                    zlo = parse_f64_bytes(toks[0].as_bytes()).unwrap_or(0.0);
                    zhi = parse_f64_bytes(toks[1].as_bytes()).unwrap_or(0.0);
                } else if toks.len() >= 6 && toks[3] == "xy" && toks[4] == "xz" && toks[5] == "yz" {
                    xy = parse_f64_bytes(toks[0].as_bytes()).unwrap_or(0.0);
                    xz = parse_f64_bytes(toks[1].as_bytes()).unwrap_or(0.0);
                    yz = parse_f64_bytes(toks[2].as_bytes()).unwrap_or(0.0);
                }
            } else if section == "Masses" {
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() >= 2
                    && let (Ok(t), Some(m)) = (toks[0].parse::<i32>(), parse_f64_bytes(toks[1].as_bytes()))
                {
                    let z = comment
                        .split_whitespace()
                        .next()
                        .and_then(|s| number_for_bytes(s.as_bytes()))
                        .or_else(|| element_from_mass(m))
                        .unwrap_or(t);
                    type_to_z.insert(t, z);
                }
            } else if section == "Atoms" {
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() < 5 {
                    continue;
                }
                let id: i64 = toks[0].parse().map_err(|_| {
                    StrucioError::parse("lammps-data", "Atoms", format!("invalid atom id '{}'", toks[0]))
                })?;
                let (atype, xi, yi, zi, q) = match atom_style {
                    "full" if toks.len() >= 7 => (
                        toks[2].parse::<i32>().unwrap_or(1),
                        4,
                        5,
                        6,
                        parse_f64_bytes(toks[3].as_bytes()),
                    ),
                    "charge" if toks.len() >= 6 => (
                        toks[1].parse::<i32>().unwrap_or(1),
                        3,
                        4,
                        5,
                        parse_f64_bytes(toks[2].as_bytes()),
                    ),
                    "molecular" | "bond" | "angle" if toks.len() >= 6 => (
                        toks[2].parse::<i32>().unwrap_or(1),
                        3,
                        4,
                        5,
                        None,
                    ),
                    _ if toks.len() >= 7 && atom_style.is_empty() => (
                        toks[2].parse::<i32>().unwrap_or(1),
                        4,
                        5,
                        6,
                        parse_f64_bytes(toks[3].as_bytes()),
                    ),
                    _ => (toks[1].parse::<i32>().unwrap_or(1), 2, 3, 4, None),
                };
                let x = parse_f64_bytes(toks[xi].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("lammps-data", "Atoms", "invalid x")
                })?;
                let y = parse_f64_bytes(toks[yi].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("lammps-data", "Atoms", "invalid y")
                })?;
                let zc = parse_f64_bytes(toks[zi].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("lammps-data", "Atoms", "invalid z")
                })?;
                let z = *type_to_z.get(&atype).unwrap_or(&atype);
                atoms.push((id, z, [x, y, zc], q));
            }
        }

        if atoms.is_empty() {
            return Err(StrucioError::parse("lammps-data", "0", "no atoms found in LAMMPS data file"));
        }
        atoms.sort_by_key(|a| a.0);
        let origin = [xlo, ylo, zlo];
        let numbers: Vec<i32> = atoms.iter().map(|a| a.1).collect();
        let positions: Vec<f64> = atoms
            .iter()
            .flat_map(|a| [a.2[0] - origin[0], a.2[1] - origin[1], a.2[2] - origin[2]])
            .collect();
        let mut frame = Frame::new(numbers, positions)?;
        if has_box {
            frame.cell = Some([
                xhi - xlo,
                0.0,
                0.0,
                xy,
                yhi - ylo,
                0.0,
                xz,
                yz,
                zhi - zlo,
            ]);
            frame.pbc = [true, true, true];
        }
        if atoms.iter().any(|a| a.3.is_some()) {
            frame.charges = Some(atoms.iter().map(|a| a.3.unwrap_or(0.0)).collect());
        }
        Ok(Self { path, frame })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::LammpsData
    }

    pub fn len(&self) -> usize {
        1
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn read_frame(&self, index: usize) -> Result<Frame> {
        if index != 0 {
            return Err(StrucioError::IndexOutOfBounds { index: index as i64, len: 1 });
        }
        Ok(self.frame.clone())
    }

    pub fn read_frames(&self) -> Result<Vec<Frame>> {
        Ok(vec![self.frame.clone()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lammps_dump_and_data() {
        let dir = tempfile::tempdir().unwrap();
        let dump = dir.path().join("md.dump");
        std::fs::write(
            &dump,
            "\
ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id element x y z fx fy fz
2 O 2.0 0.0 0.0 -0.1 0.0 0.0
1 Fe 0.0 0.0 0.0 0.1 0.0 0.0
",
        )
        .unwrap();
        let r = LammpsDumpReader::open(&dump).unwrap();
        assert_eq!(r.len(), 1);
        let f = r.read_frame(0).unwrap();
        assert_eq!(f.numbers, vec![26, 8]); // sorted by id!
        assert!((f.fmax(true).unwrap() - 0.1).abs() < 1e-12);

        let data = dir.path().join("init.lammps");
        std::fs::write(
            &data,
            "\
LAMMPS data file
2 atoms
2 atom types
0.0 5.0 xlo xhi
0.0 5.0 ylo yhi
0.0 5.0 zlo zhi

Masses

1 55.845 # Fe
2 15.999

Atoms # atomic

1 1 0.0 0.0 0.0
2 2 2.5 2.5 2.5
",
        )
        .unwrap();
        let dr = LammpsDataReader::open(&data).unwrap();
        let df = dr.read_frame(0).unwrap();
        assert_eq!(df.numbers, vec![26, 8]);
        assert!((df.cell.unwrap()[0] - 5.0).abs() < 1e-12);
    }
}
