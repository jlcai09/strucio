//! VASP `XDATCAR` trajectory reader (fixed-cell NVT/NVE and variable-cell NPT).
//!
//! Performs a single streaming pass on `open()` to record byte offsets for O(1)
//! random access via `read_frame(index)`. Supports VASP 5+ headers with positive,
//! 3-component, or negative (target-volume) lattice scaling factors, and both
//! `Direct` and `Cartesian` configuration blocks.

use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::metrics::{cell_volume, fractional_to_cartesian, inv3};
use crate::model::{FormatKind, Frame, MetaValue};

#[derive(Debug, Clone)]
struct XdatcarFrameEntry {
    /// Byte offset of the first coordinate line.
    coord_offset: u64,
    cell: [f64; 9],
    direct: bool,
    cart_scale: [f64; 3],
    numbers: Vec<i32>,
    step: Option<i64>,
    comment: String,
}

/// Indexed read-only reader for VASP `XDATCAR` trajectories.
#[derive(Debug)]
pub struct XdatcarReader {
    path: PathBuf,
    entries: Vec<XdatcarFrameEntry>,
    file: File,
}

fn parse_scale_and_cell_lines(
    scale_line: &str,
    vec_lines: [&str; 3],
    line_no: usize,
) -> Result<([f64; 9], [f64; 3])> {
    let scale_clean = scale_line.split(['!', '#']).next().unwrap_or(scale_line);
    let toks: Vec<&str> = scale_clean.split_whitespace().collect();
    if toks.len() != 1 && toks.len() != 3 {
        return Err(StrucioError::parse(
            "xdatcar",
            line_no.to_string(),
            format!("expected 1 or 3 scale factors, got {}", toks.len()),
        ));
    }
    let is_uniform = toks.len() == 1;
    let s0 = parse_f64_bytes(toks[0].as_bytes()).ok_or_else(|| {
        StrucioError::parse("xdatcar", line_no.to_string(), format!("invalid scale '{}'", toks[0]))
    })?;
    if !s0.is_finite() || s0 == 0.0 {
        return Err(StrucioError::parse(
            "xdatcar",
            line_no.to_string(),
            format!("scale factor must be finite and non-zero, got {s0}"),
        ));
    }
    let scales = if is_uniform {
        [s0, s0, s0]
    } else {
        let s1 = parse_f64_bytes(toks[1].as_bytes()).ok_or_else(|| {
            StrucioError::parse("xdatcar", line_no.to_string(), "invalid scale y")
        })?;
        let s2 = parse_f64_bytes(toks[2].as_bytes()).ok_or_else(|| {
            StrucioError::parse("xdatcar", line_no.to_string(), "invalid scale z")
        })?;
        if !s1.is_finite() || !s2.is_finite() || s0 <= 0.0 || s1 <= 0.0 || s2 <= 0.0 {
            return Err(StrucioError::parse(
                "xdatcar",
                line_no.to_string(),
                "three-component scaling factors must be finite and strictly positive",
            ));
        }
        [s0, s1, s2]
    };

    let mut cell = [0.0_f64; 9];
    for row in 0..3 {
        let l = vec_lines[row].split(['!', '#']).next().unwrap_or(vec_lines[row]);
        let vtoks: Vec<&str> = l.split_whitespace().collect();
        if vtoks.len() < 3 {
            return Err(StrucioError::parse(
                "xdatcar",
                (line_no + 1 + row).to_string(),
                "cell vector line has fewer than 3 components",
            ));
        }
        for col in 0..3 {
            let v = parse_f64_bytes(vtoks[col].as_bytes()).ok_or_else(|| {
                StrucioError::parse(
                    "xdatcar",
                    (line_no + 1 + row).to_string(),
                    format!("invalid cell float '{}'", vtoks[col]),
                )
            })?;
            if !v.is_finite() {
                return Err(StrucioError::parse(
                    "xdatcar",
                    (line_no + 1 + row).to_string(),
                    "non-finite cell vector value",
                ));
            }
            cell[row * 3 + col] = v;
        }
    }

    let cart_scale = if is_uniform && s0 < 0.0 {
        let target_vol = -s0;
        let current_vol = cell_volume(&cell);
        if inv3(&cell).is_none() || current_vol == 0.0 {
            return Err(StrucioError::parse(
                "xdatcar",
                line_no.to_string(),
                "singular or zero-volume cell with negative scale",
            ));
        }
        let s = (target_vol / current_vol).cbrt();
        for v in &mut cell {
            *v *= s;
        }
        [s, s, s]
    } else {
        for row in 0..3 {
            for col in 0..3 {
                cell[row * 3 + col] *= scales[col];
            }
        }
        scales
    };

    Ok((cell, cart_scale))
}

fn parse_species_and_counts(
    species_line: &str,
    counts_line: &str,
    line_no: usize,
) -> Result<Vec<i32>> {
    let sp_toks: Vec<&str> = species_line
        .split(['!', '#'])
        .next()
        .unwrap_or(species_line)
        .split_whitespace()
        .collect();
    let cnt_toks: Vec<&str> = counts_line
        .split(['!', '#'])
        .next()
        .unwrap_or(counts_line)
        .split_whitespace()
        .collect();

    if sp_toks.is_empty() || sp_toks.len() != cnt_toks.len() {
        return Err(StrucioError::parse(
            "xdatcar",
            line_no.to_string(),
            format!(
                "species count ({}) does not match atom count list ({})",
                sp_toks.len(),
                cnt_toks.len()
            ),
        ));
    }

    let mut numbers = Vec::new();
    for (sp, ct) in sp_toks.iter().zip(cnt_toks.iter()) {
        // Strip potential suffixes like `Fe_pv`
        let base = sp.split('_').next().unwrap_or(sp);
        let z = number_for_bytes(base.as_bytes()).ok_or_else(|| {
            StrucioError::parse(
                "xdatcar",
                line_no.to_string(),
                format!("unknown element symbol '{sp}' (VASP 4 XDATCAR without symbols is unsupported)"),
            )
        })?;
        let count: usize = ct.parse().map_err(|_| {
            StrucioError::parse(
                "xdatcar",
                (line_no + 1).to_string(),
                format!("invalid atom count '{ct}'"),
            )
        })?;
        if numbers.len().saturating_add(count) > 10_000_000 {
            return Err(StrucioError::parse(
                "xdatcar",
                (line_no + 1).to_string(),
                "atom count exceeds safety limit",
            ));
        }
        numbers.extend(std::iter::repeat_n(z, count));
    }
    if numbers.is_empty() {
        return Err(StrucioError::parse(
            "xdatcar",
            (line_no + 1).to_string(),
            "XDATCAR contains 0 atoms",
        ));
    }
    Ok(numbers)
}

fn parse_config_header(line: &str) -> Option<(bool, Option<i64>)> {
    let trimmed = line.trim();
    let lower = trimmed.to_ascii_lowercase();
    let direct = if lower.starts_with("direct") {
        true
    } else if lower.starts_with("cartesian") || lower.starts_with("kart") {
        false
    } else {
        return None;
    };
    let step = trimmed
        .split('=')
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<i64>().ok());
    Some((direct, step))
}

impl XdatcarReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut entries = Vec::new();
        let mut line = String::new();
        let mut line_no = 0usize;

        let read_next_line = |br: &mut BufReader<File>,
                              line: &mut String,
                              line_no: &mut usize|
         -> Result<Option<u64>> {
            line.clear();
            let n = br
                .read_line(line)
                .map_err(|e| StrucioError::io(&path, e))?;
            if n == 0 {
                return Ok(None);
            }
            *line_no += 1;
            let pos = br.stream_position().map_err(|e| StrucioError::io(&path, e))?;
            Ok(Some(pos))
        };

        let read_header = |br: &mut BufReader<File>,
                           comment_line: String,
                           line: &mut String,
                           line_no: &mut usize|
         -> Result<([f64; 9], [f64; 3], Vec<i32>, String)> {
            let scale_line = if read_next_line(br, line, line_no)?.is_some() {
                line.trim_end().to_string()
            } else {
                return Err(StrucioError::parse("xdatcar", line_no.to_string(), "missing scale line"));
            };
            let scale_line_no = *line_no;
            let mut vecs = [String::new(), String::new(), String::new()];
            for v in &mut vecs {
                if read_next_line(br, line, line_no)?.is_some() {
                    *v = line.trim_end().to_string();
                } else {
                    return Err(StrucioError::parse(
                        "xdatcar",
                        line_no.to_string(),
                        "missing lattice vector line",
                    ));
                }
            }
            let (cell, cart_scale) = parse_scale_and_cell_lines(
                &scale_line,
                [&vecs[0], &vecs[1], &vecs[2]],
                scale_line_no,
            )?;
            let sp_line = if read_next_line(br, line, line_no)?.is_some() {
                line.trim_end().to_string()
            } else {
                return Err(StrucioError::parse("xdatcar", line_no.to_string(), "missing species line"));
            };
            let sp_line_no = *line_no;
            let cnt_line = if read_next_line(br, line, line_no)?.is_some() {
                line.trim_end().to_string()
            } else {
                return Err(StrucioError::parse("xdatcar", line_no.to_string(), "missing counts line"));
            };
            let numbers = parse_species_and_counts(&sp_line, &cnt_line, sp_line_no)?;
            Ok((cell, cart_scale, numbers, comment_line.trim_end().to_string()))
        };

        // Initial mandatory header.
        if read_next_line(&mut br, &mut line, &mut line_no)?.is_none() {
            return Err(StrucioError::parse("xdatcar", "0", "empty XDATCAR file"));
        }
        let (mut cur_cell, mut cur_cart_scale, mut cur_numbers, mut cur_comment) =
            read_header(&mut br, line.clone(), &mut line, &mut line_no)?;

        loop {
            let Some(after_pos) = read_next_line(&mut br, &mut line, &mut line_no)? else {
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((direct, step)) = parse_config_header(trimmed) {
                let coord_offset = after_pos;
                let n = cur_numbers.len();
                let mut complete = true;
                for _ in 0..n {
                    if read_next_line(&mut br, &mut line, &mut line_no)?.is_none()
                        || line.split_whitespace().count() < 3
                    {
                        complete = false;
                        break;
                    }
                }
                if !complete {
                    break;
                }
                entries.push(XdatcarFrameEntry {
                    coord_offset,
                    cell: cur_cell,
                    direct,
                    cart_scale: cur_cart_scale,
                    numbers: cur_numbers.clone(),
                    step,
                    comment: cur_comment.clone(),
                });
            } else {
                // Variable-cell NPT XDATCAR repeats full header block between frames.
                let header_comment = line.clone();
                let (cell, cart_scale, numbers, comment) =
                    read_header(&mut br, header_comment, &mut line, &mut line_no)?;
                cur_cell = cell;
                cur_cart_scale = cart_scale;
                cur_numbers = numbers;
                cur_comment = comment;
            }
        }

        if entries.is_empty() {
            return Err(StrucioError::parse(
                "xdatcar",
                "0",
                "no complete configuration blocks found in XDATCAR",
            ));
        }

        let file = br.into_inner();
        Ok(Self {
            path,
            entries,
            file,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Xdatcar
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn read_frame(&self, index: usize) -> Result<Frame> {
        let entry = self.entries.get(index).ok_or(StrucioError::IndexOutOfBounds {
            index: index as i64,
            len: self.entries.len(),
        })?;
        let mut f = self.file.try_clone().map_err(|e| StrucioError::io(&self.path, e))?;
        f.seek(SeekFrom::Start(entry.coord_offset))
            .map_err(|e| StrucioError::io(&self.path, e))?;
        let mut br = BufReader::with_capacity(64 * 1024, f);
        let n = entry.numbers.len();
        let mut raw = Vec::with_capacity(n * 3);
        let mut line = String::new();
        for i in 0..n {
            line.clear();
            let got = br
                .read_line(&mut line)
                .map_err(|e| StrucioError::io(&self.path, e))?;
            if got == 0 {
                return Err(StrucioError::parse(
                    "xdatcar",
                    format!("frame {index}"),
                    format!("unexpected EOF reading atom {i}/{n}"),
                ));
            }
            let mut toks = line.split_whitespace();
            for col in 0..3 {
                let tok = toks.next().ok_or_else(|| {
                    StrucioError::parse(
                        "xdatcar",
                        format!("frame {index}"),
                        format!("atom {i} missing coordinate component {col}"),
                    )
                })?;
                let v = parse_f64_bytes(tok.as_bytes()).ok_or_else(|| {
                    StrucioError::parse(
                        "xdatcar",
                        format!("frame {index}"),
                        format!("invalid float '{tok}'"),
                    )
                })?;
                if !v.is_finite() {
                    return Err(StrucioError::parse(
                        "xdatcar",
                        format!("frame {index}"),
                        "non-finite atomic coordinate",
                    ));
                }
                raw.push(v);
            }
        }

        let positions = if entry.direct {
            fractional_to_cartesian(&raw, &entry.cell)
        } else {
            for i in 0..n {
                for col in 0..3 {
                    raw[i * 3 + col] *= entry.cart_scale[col];
                }
            }
            raw
        };

        let mut frame = Frame::new(entry.numbers.clone(), positions)?;
        frame.cell = Some(entry.cell);
        frame.pbc = [true, true, true];
        if let Some(step) = entry.step {
            frame.info.insert("step".to_string(), MetaValue::Int(step));
        }
        if !entry.comment.is_empty() {
            frame
                .info
                .insert("comment".to_string(), MetaValue::String(entry.comment.clone()));
        }
        Ok(frame)
    }

    pub fn read_frames(&self) -> Result<Vec<Frame>> {
        (0..self.entries.len()).map(|i| self.read_frame(i)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_fixed_and_variable_cell_xdatcar() {
        let dir = tempfile::tempdir().unwrap();
        let fixed_path = dir.path().join("XDATCAR_fixed");
        std::fs::write(
            &fixed_path,
            "\
Cu2 system
1.0
4.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
Cu
2
Direct configuration=     1
  0.00000000  0.00000000  0.00000000
  0.50000000  0.50000000  0.50000000
Direct configuration=     2
  0.10000000  0.00000000  0.00000000
  0.50000000  0.50000000  0.60000000
",
        )
        .unwrap();
        let r = XdatcarReader::open(&fixed_path).unwrap();
        assert_eq!(r.len(), 2);
        let f1 = r.read_frame(1).unwrap();
        assert_eq!(f1.numbers, vec![29, 29]);
        assert!((f1.positions[0] - 0.4).abs() < 1e-12);
        assert!((f1.positions[5] - 2.4).abs() < 1e-12);
        assert_eq!(f1.info.get("step"), Some(&MetaValue::Int(2)));

        let npt_path = dir.path().join("XDATCAR_npt");
        std::fs::write(
            &npt_path,
            "\
NPT run
1.0
4.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
O
1
Direct configuration=     1
  0.5 0.0 0.0
NPT run
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
O
1
Direct configuration=     2
  0.5 0.0 0.0
",
        )
        .unwrap();
        let r2 = XdatcarReader::open(&npt_path).unwrap();
        assert_eq!(r2.len(), 2);
        let a = r2.read_frame(0).unwrap();
        let b = r2.read_frame(1).unwrap();
        assert!((a.positions[0] - 2.0).abs() < 1e-12);
        assert!((b.positions[0] - 2.5).abs() < 1e-12);
        assert!((b.cell.unwrap()[0] - 5.0).abs() < 1e-12);
    }
}
