//! VASP `CHGCAR` / `LOCPOT` / `ELFCAR` / `PARCHG` reader (read-only).
//!
//! Parses the POSCAR-style header + atomic structure and the first volumetric scalar
//! grid (`NGX NGY NGZ` followed by density/potential values).

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::metrics::{cell_volume, fractional_to_cartesian, inv3};
use crate::model::{FormatKind, Frame, Volume};

/// Read-only reader for VASP volumetric files (`CHGCAR`, `LOCPOT`, `ELFCAR`, etc.).
#[derive(Debug, Clone)]
pub struct ChgcarReader {
    path: PathBuf,
    volume: Volume,
}

impl ChgcarReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut line = String::new();

        // Comment
        line.clear();
        if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
            return Err(StrucioError::parse("chgcar", "0", "empty file"));
        }
        // Scale
        line.clear();
        br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
        let s_toks: Vec<f64> = line
            .split_whitespace()
            .filter_map(|t| parse_f64_bytes(t.as_bytes()))
            .collect();
        if s_toks.is_empty() || !s_toks[0].is_finite() || s_toks[0] == 0.0 {
            return Err(StrucioError::parse("chgcar", "2", "invalid scale factor"));
        }
        let scales = if s_toks.len() >= 3 {
            [s_toks[0], s_toks[1], s_toks[2]]
        } else {
            [s_toks[0]; 3]
        };

        // 3 lattice vectors
        let mut cell = [0.0_f64; 9];
        for row in 0..3 {
            line.clear();
            br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() < 3 {
                return Err(StrucioError::parse("chgcar", (3 + row).to_string(), "malformed cell line"));
            }
            for col in 0..3 {
                cell[row * 3 + col] = parse_f64_bytes(t[col].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("chgcar", (3 + row).to_string(), "invalid cell float")
                })?;
            }
        }
        let cart_scale = if s_toks.len() == 1 && s_toks[0] < 0.0 {
            let v = cell_volume(&cell);
            if inv3(&cell).is_none() || v == 0.0 {
                return Err(StrucioError::parse("chgcar", "2", "singular cell"));
            }
            let s = ((-s_toks[0]) / v).cbrt();
            for x in &mut cell {
                *x *= s;
            }
            [s; 3]
        } else {
            for row in 0..3 {
                for col in 0..3 {
                    cell[row * 3 + col] *= scales[col];
                }
            }
            scales
        };

        // Species + counts (VASP 5+)
        line.clear();
        br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
        let sp_toks: Vec<String> = line.split_whitespace().map(str::to_string).collect();
        line.clear();
        br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
        let cnt_toks: Vec<usize> = line
            .split_whitespace()
            .filter_map(|t| t.parse::<usize>().ok())
            .collect();
        if sp_toks.is_empty() || sp_toks.len() != cnt_toks.len() {
            return Err(StrucioError::parse("chgcar", "6", "expected VASP 5 species and counts lines"));
        }
        let mut numbers = Vec::new();
        for (sp, c) in sp_toks.iter().zip(cnt_toks.iter()) {
            let base = sp.split('_').next().unwrap_or(sp);
            let z = number_for_bytes(base.as_bytes()).ok_or_else(|| {
                StrucioError::parse("chgcar", "6", format!("unknown element '{sp}'"))
            })?;
            numbers.extend(std::iter::repeat_n(z, *c));
        }

        // Direct/Cartesian (skip optional Selective dynamics)
        line.clear();
        br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
        let mut mode = line.trim().to_ascii_lowercase();
        if mode.starts_with('s') {
            line.clear();
            br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
            mode = line.trim().to_ascii_lowercase();
        }
        let direct = mode.starts_with('d');

        let n = numbers.len();
        let mut raw = Vec::with_capacity(n * 3);
        for i in 0..n {
            line.clear();
            br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))?;
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() < 3 {
                return Err(StrucioError::parse("chgcar", format!("atom {i}"), "malformed coordinate line"));
            }
            for col in 0..3 {
                raw.push(parse_f64_bytes(t[col].as_bytes()).ok_or_else(|| {
                    StrucioError::parse("chgcar", format!("atom {i}"), "invalid coordinate float")
                })?);
            }
        }
        let positions = if direct {
            fractional_to_cartesian(&raw, &cell)
        } else {
            for i in 0..n {
                for col in 0..3 {
                    raw[i * 3 + col] *= cart_scale[col];
                }
            }
            raw
        };

        // Find grid dimension line `NGX NGY NGZ` after blank line(s).
        let mut shape = [0usize; 3];
        let mut found_grid = false;
        while br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? > 0 {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                line.clear();
                continue;
            }
            let dims: Vec<usize> = trimmed
                .split_whitespace()
                .filter_map(|t| t.parse::<usize>().ok())
                .collect();
            if dims.len() == 3 && dims.iter().all(|&d| d > 0) {
                shape = [dims[0], dims[1], dims[2]];
                found_grid = true;
                break;
            }
            line.clear();
        }

        let mut data = Vec::new();
        if found_grid {
            let total = shape[0]
                .checked_mul(shape[1])
                .and_then(|v| v.checked_mul(shape[2]))
                .ok_or_else(|| StrucioError::parse("chgcar", "grid", "grid overflow"))?;
            if total > 128_000_000 || shape[0].max(shape[1]).max(shape[2]) > 65_536 {
                return Err(StrucioError::parse("chgcar", "grid", "grid exceeds preview limits (128M voxels / 65536 axis)"));
            }
            data.reserve(total);
            while data.len() < total {
                line.clear();
                if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                    break;
                }
                for tok in line.split_whitespace() {
                    if data.len() >= total {
                        break;
                    }
                    let v = parse_f64_bytes(tok.as_bytes())
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| {
                            StrucioError::parse(
                                "chgcar",
                                "grid",
                                format!("invalid volumetric value '{tok}'"),
                            )
                        })?;
                    data.push(v as f32);
                }
            }
            if data.len() != total {
                return Err(StrucioError::parse(
                    "chgcar",
                    "grid",
                    format!(
                        "truncated volumetric grid: expected {total} values ({}x{}x{}), got {}",
                        shape[0],
                        shape[1],
                        shape[2],
                        data.len()
                    ),
                ));
            }
        }

        let mut grid_vectors = [0.0_f64; 9];
        for ax in 0..3 {
            let div = shape[ax].max(1) as f64;
            for col in 0..3 {
                grid_vectors[ax * 3 + col] = cell[ax * 3 + col] / div;
            }
        }

        let mut frame = Frame::new(numbers, positions)?;
        frame.cell = Some(cell);
        frame.pbc = [true, true, true];
        Ok(Self {
            path,
            volume: Volume {
                frame,
                shape,
                origin: [0.0; 3],
                grid_vectors,
                data,
            },
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Chgcar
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
