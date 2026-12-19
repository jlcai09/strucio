//! Protein Data Bank (`.pdb`) structure and multi-model trajectory reader.
//!
//! Parses `CRYST1` unit cells, `ATOM`/`HETATM` fixed-column records (element from
//! columns 77–78 with atom-name fallback), and `MODEL`/`ENDMDL` frames.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::model::{FormatKind, Frame};

/// Read-only reader for `.pdb` files (single or multi-`MODEL`).
#[derive(Debug, Clone)]
pub struct PdbReader {
    path: PathBuf,
    frames: Vec<Frame>,
}

fn cell_from_cryst1(line: &str) -> Option<[f64; 9]> {
    if line.len() < 54 {
        return None;
    }
    let a = parse_f64_bytes(line.get(6..15)?.trim().as_bytes())?;
    let b = parse_f64_bytes(line.get(15..24)?.trim().as_bytes())?;
    let c = parse_f64_bytes(line.get(24..33)?.trim().as_bytes())?;
    let alpha = parse_f64_bytes(line.get(33..40)?.trim().as_bytes())?;
    let beta = parse_f64_bytes(line.get(40..47)?.trim().as_bytes())?;
    let gamma = parse_f64_bytes(line.get(47..54)?.trim().as_bytes())?;
    if a <= 0.0 || b <= 0.0 || c <= 0.0 {
        return None;
    }
    let deg = std::f64::consts::PI / 180.0;
    let cos_a = (alpha * deg).cos();
    let cos_b = (beta * deg).cos();
    let cos_g = (gamma * deg).cos();
    let sin_g = (gamma * deg).sin();
    if sin_g.abs() < 1e-12 {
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

fn parse_pdb_element(line: &str) -> Option<i32> {
    let normalize_and_lookup = |raw: &str| -> Option<i32> {
        let letters: String = raw.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if letters.is_empty() {
            return None;
        }
        let mut ch = letters.chars();
        let mut norm = String::new();
        if let Some(f) = ch.next() {
            norm.push(f.to_ascii_uppercase());
            for c in ch {
                norm.push(c.to_ascii_lowercase());
            }
        }
        number_for_bytes(norm.as_bytes()).or_else(|| {
            if norm.len() > 1 {
                number_for_bytes(norm[..1].as_bytes())
            } else {
                None
            }
        })
    };

    if let Some(el_col) = line.get(76..78).map(str::trim)
        && !el_col.is_empty()
        && let Some(z) = normalize_and_lookup(el_col)
    {
        return Some(z);
    }
    let name_col = line.get(12..16)?.trim();
    normalize_and_lookup(name_col)
}

impl PdbReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut line = String::new();

        let mut frames = Vec::new();
        let mut cell: Option<[f64; 9]> = None;
        let mut numbers: Vec<i32> = Vec::new();
        let mut positions: Vec<f64> = Vec::new();

        let flush = |frames: &mut Vec<Frame>,
                     numbers: &mut Vec<i32>,
                     positions: &mut Vec<f64>,
                     cell: Option<[f64; 9]>|
         -> Result<()> {
            if numbers.is_empty() {
                return Ok(());
            }
            let mut f = Frame::new(std::mem::take(numbers), std::mem::take(positions))?;
            f.cell = cell;
            f.pbc = [cell.is_some(); 3];
            frames.push(f);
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
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.starts_with("CRYST1") {
                cell = cell_from_cryst1(trimmed);
            } else if trimmed.starts_with("ATOM  ") || trimmed.starts_with("HETATM") {
                let x = trimmed
                    .get(30..38)
                    .and_then(|s| parse_f64_bytes(s.trim().as_bytes()))
                    .ok_or_else(|| StrucioError::parse("pdb", "ATOM", "invalid x coordinate"))?;
                let y = trimmed
                    .get(38..46)
                    .and_then(|s| parse_f64_bytes(s.trim().as_bytes()))
                    .ok_or_else(|| StrucioError::parse("pdb", "ATOM", "invalid y coordinate"))?;
                let z_coord = trimmed
                    .get(46..54)
                    .and_then(|s| parse_f64_bytes(s.trim().as_bytes()))
                    .ok_or_else(|| StrucioError::parse("pdb", "ATOM", "invalid z coordinate"))?;
                if !x.is_finite() || !y.is_finite() || !z_coord.is_finite() {
                    return Err(StrucioError::parse("pdb", "ATOM", "non-finite coordinates"));
                }
                let elem = parse_pdb_element(trimmed)
                    .ok_or_else(|| StrucioError::parse("pdb", "ATOM", "unknown element"))?;
                numbers.push(elem);
                positions.extend_from_slice(&[x, y, z_coord]);
            } else if trimmed.starts_with("ENDMDL") {
                flush(&mut frames, &mut numbers, &mut positions, cell)?;
            }
        }
        flush(&mut frames, &mut numbers, &mut positions, cell)?;

        if frames.is_empty() {
            return Err(StrucioError::parse("pdb", "0", "no ATOM/HETATM records found"));
        }
        Ok(Self { path, frames })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Pdb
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
    fn reads_multi_model_pdb_with_cryst1() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("water.pdb");
        std::fs::write(
            &path,
            "\
CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1
MODEL        1
ATOM      1  O   WAT A   1       0.000   0.000   0.000  1.00  0.00           O
ATOM      2  H1  WAT A   1       0.960   0.000   0.000  1.00  0.00           H
ENDMDL
MODEL        2
ATOM      1  O   WAT A   1       0.100   0.000   0.000  1.00  0.00           O
ATOM      2  H1  WAT A   1       1.060   0.000   0.000  1.00  0.00           H
ENDMDL
END
",
        )
        .unwrap();
        let r = PdbReader::open(&path).unwrap();
        assert_eq!(r.len(), 2);
        let f1 = r.read_frame(1).unwrap();
        assert_eq!(f1.numbers, vec![8, 1]);
        assert!((f1.positions[0] - 0.1).abs() < 1e-12);
        assert!((f1.cell.unwrap()[0] - 10.0).abs() < 1e-12);
    }
}
