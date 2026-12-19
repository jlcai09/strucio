//! DMol3 / BIOSYM `.arc` multi-frame trajectory reader (read-only).
//!
//! Parses `PBC=ON`/`PBC=OFF`, `PBC a b c alpha beta gamma`, and atom rows delimited by `end`.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::model::{FormatKind, Frame};

/// Read-only reader for DMol3 / BIOSYM `.arc` trajectory files.
#[derive(Debug, Clone)]
pub struct DmolArcReader {
    path: PathBuf,
    frames: Vec<Frame>,
}

fn cell_from_params(a: f64, b: f64, c: f64, alpha: f64, beta: f64, gamma: f64) -> Option<[f64; 9]> {
    let deg = std::f64::consts::PI / 180.0;
    let cos_a = (alpha * deg).cos();
    let cos_b = (beta * deg).cos();
    let cos_g = (gamma * deg).cos();
    let sin_g = (gamma * deg).sin();
    if a <= 0.0 || b <= 0.0 || c <= 0.0 || sin_g.abs() < 1e-12 {
        return None;
    }
    let bx = b * cos_g;
    let by = b * sin_g;
    let cx = c * cos_b;
    let cy = c * (cos_a - cos_b * cos_g) / sin_g;
    let cz_sq = c * c - cx * cx - cy * cy;
    if cz_sq <= 1e-14 {
        return None;
    }
    Some([a, 0.0, 0.0, bx, by, 0.0, cx, cy, cz_sq.sqrt()])
}

impl DmolArcReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut line = String::new();

        let mut pbc_on = false;
        let mut in_frame = false;
        let mut cell: Option<[f64; 9]> = None;
        let mut numbers: Vec<i32> = Vec::new();
        let mut positions: Vec<f64> = Vec::new();
        let mut frames = Vec::new();

        loop {
            line.clear();
            if br.read_line(&mut line).map_err(|e| StrucioError::io(&path, e))? == 0 {
                break;
            }
            let t = line.trim();
            if t.is_empty() || t.starts_with("!BIOSYM") {
                continue;
            }
            if t.starts_with("PBC=ON") {
                pbc_on = true;
                continue;
            }
            if t.starts_with("PBC=OFF") {
                pbc_on = false;
                continue;
            }
            if t.starts_with("!DATE") {
                in_frame = true;
                cell = None;
                numbers.clear();
                positions.clear();
                continue;
            }
            if t.starts_with("PBC ") && pbc_on {
                let vals: Vec<f64> = t["PBC ".len()..]
                    .split_whitespace()
                    .take(6)
                    .filter_map(|s| parse_f64_bytes(s.as_bytes()))
                    .collect();
                if vals.len() == 6 {
                    cell = cell_from_params(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]);
                }
                continue;
            }
            if t == "end" {
                if in_frame && !numbers.is_empty() {
                    let mut frame =
                        Frame::new(std::mem::take(&mut numbers), std::mem::take(&mut positions))?;
                    frame.cell = if pbc_on { cell } else { None };
                    frame.pbc = [pbc_on && cell.is_some(); 3];
                    frames.push(frame);
                }
                in_frame = false;
                continue;
            }
            if in_frame {
                let toks: Vec<&str> = t.split_whitespace().collect();
                if toks.len() < 8 {
                    return Err(StrucioError::parse(
                        "dmol-arc",
                        format!("frame {}", frames.len()),
                        format!("malformed atom line (expected >=8 columns, got {})", toks.len()),
                    ));
                }
                let x = parse_f64_bytes(toks[1].as_bytes())
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        StrucioError::parse("dmol-arc", format!("frame {}", frames.len()), "invalid x coordinate")
                    })?;
                let y = parse_f64_bytes(toks[2].as_bytes())
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        StrucioError::parse("dmol-arc", format!("frame {}", frames.len()), "invalid y coordinate")
                    })?;
                let zc = parse_f64_bytes(toks[3].as_bytes())
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        StrucioError::parse("dmol-arc", format!("frame {}", frames.len()), "invalid z coordinate")
                    })?;
                let sym = toks[7];
                let z = number_for_bytes(sym.as_bytes()).ok_or_else(|| {
                    StrucioError::parse(
                        "dmol-arc",
                        format!("frame {}", frames.len()),
                        format!("unknown element symbol '{sym}'"),
                    )
                })?;
                numbers.push(z);
                positions.extend_from_slice(&[x, y, zc]);
            }
        }

        if frames.is_empty() {
            return Err(StrucioError::parse("dmol-arc", "0", "no complete frames found in ARC"));
        }
        Ok(Self { path, frames })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::DmolArc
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
