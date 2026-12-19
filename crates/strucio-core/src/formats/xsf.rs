//! XCrySDen `.xsf` structure and animated trajectory reader (read-only).
//!
//! Supports `CRYSTAL`, `SLAB`, `POLYMER`, `MOLECULE`, `PRIMVEC`, `PRIMCOORD`, `ATOMS`,
//! and `ANIMSTEPS`, including optional per-atom force columns.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::model::{FormatKind, Frame};

/// Read-only reader for XCrySDen `.xsf` files.
#[derive(Debug, Clone)]
pub struct XsfReader {
    path: PathBuf,
    frames: Vec<Frame>,
}

fn parse_elem(tok: &str) -> Option<i32> {
    if let Ok(z) = tok.parse::<i32>() {
        return (1..=118).contains(&z).then_some(z);
    }
    number_for_bytes(tok.as_bytes())
}

impl XsfReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut text = String::new();
        f.read_to_string(&mut text)
            .map_err(|e| StrucioError::io(&path, e))?;

        let lines: Vec<&str> = text.lines().collect();
        let mut i = 0usize;
        let mut pbc = [false; 3];
        let mut last_cell: Option<[f64; 9]> = None;
        let mut frames = Vec::new();

        while i < lines.len() {
            let line = lines[i].trim();
            i += 1;
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let head = line.split_whitespace().next().unwrap_or("");
            match head {
                "CRYSTAL" => pbc = [true, true, true],
                "SLAB" => pbc = [true, true, false],
                "POLYMER" => pbc = [true, false, false],
                "MOLECULE" => pbc = [false, false, false],
                "PRIMVEC" => {
                    let mut cell = [0.0_f64; 9];
                    for row in 0..3 {
                        if i >= lines.len() {
                            return Err(StrucioError::parse("xsf", "PRIMVEC", "unexpected EOF"));
                        }
                        let t: Vec<&str> = lines[i].split_whitespace().collect();
                        i += 1;
                        if t.len() < 3 {
                            return Err(StrucioError::parse("xsf", "PRIMVEC", "malformed lattice line"));
                        }
                        for col in 0..3 {
                            cell[row * 3 + col] = parse_f64_bytes(t[col].as_bytes()).ok_or_else(|| {
                                StrucioError::parse("xsf", "PRIMVEC", "invalid float")
                            })?;
                        }
                    }
                    last_cell = Some(cell);
                }
                "PRIMCOORD" => {
                    if i >= lines.len() {
                        return Err(StrucioError::parse("xsf", "PRIMCOORD", "missing count line"));
                    }
                    let count_tok = lines[i].split_whitespace().next().unwrap_or("0");
                    let n: usize = count_tok.parse().map_err(|_| {
                        StrucioError::parse("xsf", "PRIMCOORD", "invalid atom count")
                    })?;
                    i += 1;
                    let mut numbers = Vec::with_capacity(n);
                    let mut positions = Vec::with_capacity(n * 3);
                    let mut forces = Vec::with_capacity(n * 3);
                    let mut has_forces = true;
                    for _ in 0..n {
                        if i >= lines.len() {
                            return Err(StrucioError::parse("xsf", "PRIMCOORD", "unexpected EOF"));
                        }
                        let t: Vec<&str> = lines[i].split_whitespace().collect();
                        i += 1;
                        if t.len() < 4 {
                            return Err(StrucioError::parse("xsf", "PRIMCOORD", "malformed atom line"));
                        }
                        let z = parse_elem(t[0]).ok_or_else(|| {
                            StrucioError::parse("xsf", "PRIMCOORD", format!("unknown element '{}'", t[0]))
                        })?;
                        numbers.push(z);
                        for k in 1..4 {
                            positions.push(parse_f64_bytes(t[k].as_bytes()).ok_or_else(|| {
                                StrucioError::parse("xsf", "PRIMCOORD", "invalid coordinate")
                            })?);
                        }
                        if t.len() >= 7 {
                            for k in 4..7 {
                                let fv = parse_f64_bytes(t[k].as_bytes())
                                    .filter(|v| v.is_finite())
                                    .ok_or_else(|| {
                                        StrucioError::parse(
                                            "xsf",
                                            "PRIMCOORD",
                                            format!("invalid force component '{}'", t[k]),
                                        )
                                    })?;
                                forces.push(fv);
                            }
                        } else {
                            has_forces = false;
                        }
                    }
                    let mut frame = Frame::new(numbers, positions)?;
                    frame.cell = last_cell;
                    frame.pbc = if last_cell.is_some() { pbc } else { [false; 3] };
                    if has_forces && forces.len() == frame.n_atoms() * 3 {
                        frame.forces = Some(forces);
                    }
                    frames.push(frame);
                }
                "ATOMS" => {
                    let mut numbers = Vec::new();
                    let mut positions = Vec::new();
                    let mut forces = Vec::new();
                    let mut has_forces = true;
                    while i < lines.len() {
                        let l = lines[i].trim();
                        if l.is_empty() || l.starts_with('#') {
                            i += 1;
                            continue;
                        }
                        let t: Vec<&str> = l.split_whitespace().collect();
                        if t.len() < 4 || parse_elem(t[0]).is_none() {
                            break;
                        }
                        i += 1;
                        numbers.push(parse_elem(t[0]).unwrap());
                        for k in 1..4 {
                            positions.push(parse_f64_bytes(t[k].as_bytes()).ok_or_else(|| {
                                StrucioError::parse("xsf", "ATOMS", "invalid coordinate")
                            })?);
                        }
                        if t.len() >= 7 {
                            for k in 4..7 {
                                let fv = parse_f64_bytes(t[k].as_bytes())
                                    .filter(|v| v.is_finite())
                                    .ok_or_else(|| {
                                        StrucioError::parse(
                                            "xsf",
                                            "ATOMS",
                                            format!("invalid force component '{}'", t[k]),
                                        )
                                    })?;
                                forces.push(fv);
                            }
                        } else {
                            has_forces = false;
                        }
                    }
                    if !numbers.is_empty() {
                        let mut frame = Frame::new(numbers, positions)?;
                        frame.pbc = [false; 3];
                        if has_forces && forces.len() == frame.n_atoms() * 3 {
                            frame.forces = Some(forces);
                        }
                        frames.push(frame);
                    }
                }
                _ => {}
            }
        }

        if frames.is_empty() {
            return Err(StrucioError::parse("xsf", "0", "no structures found in XSF"));
        }
        Ok(Self { path, frames })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Xsf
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
