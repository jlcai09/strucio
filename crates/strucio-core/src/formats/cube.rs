//! Gaussian `.cube` / `.cub` volumetric grid and structure reader (read-only).
//!
//! Converts Bohr coordinates/grid vectors to Ångström using CODATA 2018
//! (`0.529177210903`). Handles negative atom counts indicating an extra orbital header line.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::model::{FormatKind, Frame, Volume};

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// Read-only reader for Gaussian `.cube` / `.cub` files.
#[derive(Debug, Clone)]
pub struct CubeReader {
    path: PathBuf,
    volume: Volume,
}

impl CubeReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut line = String::new();

        // Two comment lines.
        for _ in 0..2 {
            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                return Err(StrucioError::parse("cube", "header", "unexpected EOF in comments"));
            }
        }

        // natoms, origin_x, origin_y, origin_z
        line.clear();
        br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 4 {
            return Err(StrucioError::parse("cube", "3", "malformed natoms/origin line"));
        }
        let raw_natoms: i64 = toks[0].parse().map_err(|_| {
            StrucioError::parse("cube", "3", format!("invalid atom count '{}'", toks[0]))
        })?;
        let has_orbital_line = raw_natoms < 0;
        let natoms = raw_natoms.unsigned_abs() as usize;
        if natoms > 1_000_000 {
            return Err(StrucioError::parse("cube", "3", "atom count exceeds safety limit"));
        }
        let origin_raw = [
            parse_f64_bytes(toks[1].as_bytes())
                .filter(|v| v.is_finite())
                .ok_or_else(|| StrucioError::parse("cube", "3", "invalid origin x"))?,
            parse_f64_bytes(toks[2].as_bytes())
                .filter(|v| v.is_finite())
                .ok_or_else(|| StrucioError::parse("cube", "3", "invalid origin y"))?,
            parse_f64_bytes(toks[3].as_bytes())
                .filter(|v| v.is_finite())
                .ok_or_else(|| StrucioError::parse("cube", "3", "invalid origin z"))?,
        ];

        // 3 voxel vector lines: N_i, vx, vy, vz (negative N_i means values already in Ångström).
        let mut shape = [0usize; 3];
        let mut grid_vectors = [0.0_f64; 9];
        let mut cell = [0.0_f64; 9];
        let mut unit_scale = BOHR_TO_ANGSTROM;
        for ax in 0..3 {
            line.clear();
            br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() < 4 {
                return Err(StrucioError::parse("cube", (4 + ax).to_string(), "malformed grid axis line"));
            }
            let n_i: i64 = t[0].parse().map_err(|_| {
                StrucioError::parse("cube", (4 + ax).to_string(), "invalid grid count")
            })?;
            if ax == 0 && n_i < 0 {
                unit_scale = 1.0;
            }
            shape[ax] = n_i.unsigned_abs() as usize;
            let vx = parse_f64_bytes(t[1].as_bytes())
                .filter(|v| v.is_finite())
                .ok_or_else(|| StrucioError::parse("cube", (4 + ax).to_string(), "invalid grid vector x"))?
                * unit_scale;
            let vy = parse_f64_bytes(t[2].as_bytes())
                .filter(|v| v.is_finite())
                .ok_or_else(|| StrucioError::parse("cube", (4 + ax).to_string(), "invalid grid vector y"))?
                * unit_scale;
            let vz = parse_f64_bytes(t[3].as_bytes())
                .filter(|v| v.is_finite())
                .ok_or_else(|| StrucioError::parse("cube", (4 + ax).to_string(), "invalid grid vector z"))?
                * unit_scale;
            grid_vectors[ax * 3] = vx;
            grid_vectors[ax * 3 + 1] = vy;
            grid_vectors[ax * 3 + 2] = vz;
            cell[ax * 3] = vx * shape[ax] as f64;
            cell[ax * 3 + 1] = vy * shape[ax] as f64;
            cell[ax * 3 + 2] = vz * shape[ax] as f64;
        }
        let origin = [
            origin_raw[0] * unit_scale,
            origin_raw[1] * unit_scale,
            origin_raw[2] * unit_scale,
        ];

        let mut numbers = Vec::with_capacity(natoms);
        let mut positions = Vec::with_capacity(natoms * 3);
        let mut charges = Vec::with_capacity(natoms);
        for i in 0..natoms {
            line.clear();
            br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() < 5 {
                return Err(StrucioError::parse("cube", format!("atom {i}"), "malformed atom line"));
            }
            let z: i32 = t[0].parse().map_err(|_| {
                StrucioError::parse("cube", format!("atom {i}"), "invalid atomic number")
            })?;
            let q = parse_f64_bytes(t[1].as_bytes()).unwrap_or(0.0);
            let x = parse_f64_bytes(t[2].as_bytes()).unwrap_or(0.0) * unit_scale;
            let y = parse_f64_bytes(t[3].as_bytes()).unwrap_or(0.0) * unit_scale;
            let zc = parse_f64_bytes(t[4].as_bytes()).unwrap_or(0.0) * unit_scale;
            numbers.push(z);
            charges.push(q);
            positions.extend_from_slice(&[x, y, zc]);
        }

        if has_orbital_line {
            line.clear();
            br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
        }

        let total_pts = shape[0]
            .checked_mul(shape[1])
            .and_then(|v| v.checked_mul(shape[2]))
            .ok_or_else(|| StrucioError::parse("cube", "grid", "grid size overflow"))?;
        if total_pts > 128_000_000 || shape[0].max(shape[1]).max(shape[2]) > 65_536 {
            return Err(StrucioError::parse("cube", "grid", "grid exceeds preview limits (128M voxels / 65536 axis)"));
        }
        let mut data = Vec::with_capacity(total_pts);
        while data.len() < total_pts {
            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                return Err(StrucioError::parse("cube", "grid", "unexpected EOF in volumetric data"));
            }
            for tok in line.split_whitespace() {
                if data.len() >= total_pts {
                    break;
                }
                let v = parse_f64_bytes(tok.as_bytes()).ok_or_else(|| {
                    StrucioError::parse("cube", "grid", format!("invalid voxel float '{tok}'"))
                })?;
                data.push(v as f32);
            }
        }

        let mut frame = Frame::new(numbers, positions)?;
        frame.cell = Some(cell);
        frame.pbc = [true, true, true];
        frame.charges = Some(charges);
        Ok(Self {
            path,
            volume: Volume {
                frame,
                shape,
                origin,
                grid_vectors,
                data,
            },
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Cube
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
        Ok(self.volume.frame.clone())
    }

    pub fn read_frames(&self) -> Result<Vec<Frame>> {
        Ok(vec![self.volume.frame.clone()])
    }

    pub fn volume(&self) -> &Volume {
        &self.volume
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_cube_structure_and_grid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.cube");
        std::fs::write(
            &path,
            "\
Comment 1
Comment 2
  1   0.0   0.0   0.0
  2   1.0   0.0   0.0
  2   0.0   1.0   0.0
  2   0.0   0.0   1.0
  1   1.0   0.0   0.0   0.0
  0.1 0.2 0.3 0.4 0.5 0.6
  0.7 0.8
",
        )
        .unwrap();
        let r = CubeReader::open(&path).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r.volume().shape, [2, 2, 2]);
        assert_eq!(r.volume().data.len(), 8);
        assert!((r.volume().data[7] - 0.8).abs() < 1e-6);
        assert!((r.volume().frame.cell.unwrap()[0] - 2.0 * BOHR_TO_ANGSTROM).abs() < 1e-12);
    }
}
