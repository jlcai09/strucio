//! Crystallographic Information File (`.cif`) reader.
//!
//! Parses cell lengths/angles (`_cell_length_*`, `_cell_angle_*`), `_atom_site_` loops
//! (fractional or Cartesian coordinates, stripping site label digits), and affine
//! symmetry operations (`_space_group_symop_operation_xyz` / `_symmetry_equiv_pos_as_xyz`)
//! with periodic deduplication.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::elements::number_for_bytes;
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::metrics::fractional_to_cartesian;
use crate::model::{FormatKind, Frame, MetaValue};

/// Multi-block read-only reader for `.cif` files.
#[derive(Debug, Clone)]
pub struct CifReader {
    path: PathBuf,
    frames: Vec<Frame>,
}

impl CifReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut text = String::new();
        f.read_to_string(&mut text)
            .map_err(|e| StrucioError::io(&path, e))?;
        let frames = parse_str(&text)?;
        Ok(Self { path, frames })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Cif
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

/// Tokenize a single CIF line respecting `'...'` and `"..."` quotes and `#` comments.
fn tokenize_cif_line(line: &str) -> Vec<String> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
            i += 1;
            let start = i;
            while i < bytes.len() {
                if bytes[i] == q && (i + 1 >= bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
                    break;
                }
                i += 1;
            }
            out.push(String::from_utf8_lossy(&bytes[start..i]).into_owned());
            if i < bytes.len() && bytes[i] == q {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(String::from_utf8_lossy(&bytes[start..i]).into_owned());
        }
    }
    out
}

/// Parse a CIF float stripping optional uncertainty parentheses like `4.5937(2)`.
fn parse_cif_float(tok: &str) -> Option<f64> {
    let core = tok.split('(').next()?.trim();
    if core.is_empty() || core == "." || core == "?" {
        return None;
    }
    let v = parse_f64_bytes(core.as_bytes())?;
    v.is_finite().then_some(v)
}

/// Build ASE row-major 3x3 cell from lattice lengths (Å) and angles (degrees).
fn cell_from_parameters(a: f64, b: f64, c: f64, alpha: f64, beta: f64, gamma: f64) -> Result<[f64; 9]> {
    let deg = std::f64::consts::PI / 180.0;
    let cos_a = (alpha * deg).cos();
    let cos_b = (beta * deg).cos();
    let cos_g = (gamma * deg).cos();
    let sin_g = (gamma * deg).sin();
    if sin_g.abs() < 1e-12 || a <= 0.0 || b <= 0.0 || c <= 0.0 {
        return Err(StrucioError::parse("cif", "cell", "degenerate unit cell parameters"));
    }
    let ax = a;
    let bx = b * cos_g;
    let by = b * sin_g;
    let cx = c * cos_b;
    let cy = c * (cos_a - cos_b * cos_g) / sin_g;
    let cz_sq = c * c - cx * cx - cy * cy;
    if cz_sq <= 1e-14 {
        return Err(StrucioError::parse("cif", "cell", "invalid unit cell angles (non-positive volume)"));
    }
    let cz = cz_sq.sqrt();
    Ok([ax, 0.0, 0.0, bx, by, 0.0, cx, cy, cz])
}

/// Parse one element symbol from `_atom_site_type_symbol` or `_atom_site_label`.
fn parse_cif_element(tok: &str) -> Option<i32> {
    let letters: String = tok
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return None;
    }
    let normalize = |s: &str| -> String {
        let mut ch = s.chars();
        let mut out = String::new();
        if let Some(f) = ch.next() {
            out.push(f.to_ascii_uppercase());
            for c in ch {
                out.push(c.to_ascii_lowercase());
            }
        }
        out
    };
    let norm = normalize(&letters);
    if let Some(z) = number_for_bytes(norm.as_bytes()) {
        return Some(z);
    }
    if norm.len() > 1 {
        let one = &norm[..1];
        return number_for_bytes(one.as_bytes());
    }
    None
}

/// One affine symmetry operation: `r' = R * r + t`.
#[derive(Debug, Clone, Copy)]
struct SymOp {
    rot: [[f64; 3]; 3],
    trans: [f64; 3],
}

fn parse_symop_expr(expr: &str) -> Result<[f64; 4]> {
    let mut coeffs = [0.0_f64; 4]; // [x, y, z, const]
    let clean: String = expr.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let lower = clean.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let mut sign = 1.0_f64;
        if bytes[i] == b'+' {
            i += 1;
        } else if bytes[i] == b'-' {
            sign = -1.0;
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i] != b'+' && bytes[i] != b'-' {
            i += 1;
        }
        let term = &lower[start..i];
        if term.is_empty() {
            continue;
        }
        if let Some(var) = ['x', 'y', 'z'].iter().position(|&v| term.ends_with(v)) {
            let coef_s = term[..term.len() - 1].trim_end_matches('*');
            let val = if coef_s.is_empty() {
                1.0
            } else if let Some((num, den)) = coef_s.split_once('/') {
                let n = parse_f64_bytes(num.as_bytes()).ok_or_else(|| {
                    StrucioError::parse("cif", "symop", format!("invalid symop term '{term}'"))
                })?;
                let d = parse_f64_bytes(den.as_bytes()).ok_or_else(|| {
                    StrucioError::parse("cif", "symop", format!("invalid symop term '{term}'"))
                })?;
                n / d
            } else {
                parse_f64_bytes(coef_s.as_bytes()).ok_or_else(|| {
                    StrucioError::parse("cif", "symop", format!("invalid symop term '{term}'"))
                })?
            };
            coeffs[var] += sign * val;
        } else if let Some((num, den)) = term.split_once('/') {
            let n = parse_f64_bytes(num.as_bytes()).ok_or_else(|| {
                StrucioError::parse("cif", "symop", format!("invalid symop fraction '{term}'"))
            })?;
            let d = parse_f64_bytes(den.as_bytes()).ok_or_else(|| {
                StrucioError::parse("cif", "symop", format!("invalid symop fraction '{term}'"))
            })?;
            if d == 0.0 {
                return Err(StrucioError::parse("cif", "symop", "zero denominator in symop"));
            }
            coeffs[3] += sign * (n / d);
        } else {
            let v = parse_f64_bytes(term.as_bytes()).ok_or_else(|| {
                StrucioError::parse("cif", "symop", format!("invalid symop constant '{term}'"))
            })?;
            coeffs[3] += sign * v;
        }
    }
    Ok(coeffs)
}

fn parse_symop(s: &str) -> Result<SymOp> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(StrucioError::parse(
            "cif",
            "symop",
            format!("expected 3 symmetry components, got '{s}'"),
        ));
    }
    let rx = parse_symop_expr(parts[0])?;
    let ry = parse_symop_expr(parts[1])?;
    let rz = parse_symop_expr(parts[2])?;
    Ok(SymOp {
        rot: [
            [rx[0], rx[1], rx[2]],
            [ry[0], ry[1], ry[2]],
            [rz[0], rz[1], rz[2]],
        ],
        trans: [rx[3], ry[3], rz[3]],
    })
}

fn wrap01(v: f64) -> f64 {
    let mut r = v - v.floor();
    if r >= 1.0 - 1e-9 || r < 1e-9 {
        r = 0.0;
    }
    r
}

fn periodic_close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    for k in 0..3 {
        let mut d = (a[k] - b[k]).abs();
        d -= d.round();
        if d.abs() > tol {
            return false;
        }
    }
    true
}

fn parse_block(name: &str, lines: &[&str]) -> Result<Option<Frame>> {
    let mut tags: HashMap<String, String> = HashMap::new();
    let mut symops: Vec<SymOp> = Vec::new();
    let mut sites: Vec<(i32, [f64; 3], bool)> = Vec::new(); // (Z, coord, is_frac)

    let mut i = 0usize;
    while i < lines.len() {
        let toks = tokenize_cif_line(lines[i]);
        i += 1;
        if toks.is_empty() {
            continue;
        }
        if toks[0].eq_ignore_ascii_case("loop_") {
            let mut headers = Vec::new();
            while i < lines.len() {
                let t = lines[i].trim();
                if t.starts_with('_') {
                    headers.push(t.split_whitespace().next().unwrap().to_ascii_lowercase());
                    i += 1;
                } else if t.is_empty() || t.starts_with('#') {
                    i += 1;
                } else {
                    break;
                }
            }
            if headers.is_empty() {
                continue;
            }
            // Collect all row tokens until next tag/loop/data_ block.
            let mut vals: Vec<String> = Vec::new();
            while i < lines.len() {
                let t = lines[i].trim();
                if t.is_empty() || t.starts_with('#') {
                    i += 1;
                    continue;
                }
                if t.starts_with('_')
                    || t.eq_ignore_ascii_case("loop_")
                    || t.to_ascii_lowercase().starts_with("data_")
                {
                    break;
                }
                vals.extend(tokenize_cif_line(lines[i]));
                i += 1;
            }
            let ncols = headers.len();
            if vals.len() < ncols {
                continue;
            }
            let nrows = vals.len() / ncols;

            // Check symmetry operations loop.
            if let Some(sym_col) = headers.iter().position(|h| {
                h == "_space_group_symop_operation_xyz" || h == "_symmetry_equiv_pos_as_xyz"
            }) {
                for r in 0..nrows {
                    let s = &vals[r * ncols + sym_col];
                    if let Ok(op) = parse_symop(s) {
                        symops.push(op);
                    }
                }
            }

            // Check atom sites loop.
            let type_col = headers.iter().position(|h| h == "_atom_site_type_symbol");
            let label_col = headers.iter().position(|h| h == "_atom_site_label");
            let fx = headers.iter().position(|h| h == "_atom_site_fract_x");
            let fy = headers.iter().position(|h| h == "_atom_site_fract_y");
            let fz = headers.iter().position(|h| h == "_atom_site_fract_z");
            let cx = headers.iter().position(|h| h == "_atom_site_cartn_x");
            let cy = headers.iter().position(|h| h == "_atom_site_cartn_y");
            let cz = headers.iter().position(|h| h == "_atom_site_cartn_z");

            if (type_col.is_some() || label_col.is_some())
                && ((fx.is_some() && fy.is_some() && fz.is_some())
                    || (cx.is_some() && cy.is_some() && cz.is_some()))
            {
                let (xcol, ycol, zcol, is_frac) = if let (Some(x), Some(y), Some(z)) = (fx, fy, fz) {
                    (x, y, z, true)
                } else {
                    (cx.unwrap(), cy.unwrap(), cz.unwrap(), false)
                };
                for r in 0..nrows {
                    let row = &vals[r * ncols..(r + 1) * ncols];
                    let elem = type_col
                        .and_then(|c| parse_cif_element(&row[c]))
                        .or_else(|| label_col.and_then(|c| parse_cif_element(&row[c])))
                        .ok_or_else(|| {
                            StrucioError::parse("cif", name, "cannot determine atom element symbol")
                        })?;
                    let x = parse_cif_float(&row[xcol]).ok_or_else(|| {
                        StrucioError::parse("cif", name, format!("invalid x coord '{}'", row[xcol]))
                    })?;
                    let y = parse_cif_float(&row[ycol]).ok_or_else(|| {
                        StrucioError::parse("cif", name, format!("invalid y coord '{}'", row[ycol]))
                    })?;
                    let z = parse_cif_float(&row[zcol]).ok_or_else(|| {
                        StrucioError::parse("cif", name, format!("invalid z coord '{}'", row[zcol]))
                    })?;
                    sites.push((elem, [x, y, z], is_frac));
                }
            }
        } else if toks[0].starts_with('_') && toks.len() >= 2 {
            tags.insert(toks[0].to_ascii_lowercase(), toks[1].clone());
        }
    }

    if sites.is_empty() {
        return Ok(None);
    }

    let cell = if let (Some(a), Some(b), Some(c)) = (
        tags.get("_cell_length_a").and_then(|s| parse_cif_float(s)),
        tags.get("_cell_length_b").and_then(|s| parse_cif_float(s)),
        tags.get("_cell_length_c").and_then(|s| parse_cif_float(s)),
    ) {
        let alpha = tags
            .get("_cell_angle_alpha")
            .and_then(|s| parse_cif_float(s))
            .unwrap_or(90.0);
        let beta = tags
            .get("_cell_angle_beta")
            .and_then(|s| parse_cif_float(s))
            .unwrap_or(90.0);
        let gamma = tags
            .get("_cell_angle_gamma")
            .and_then(|s| parse_cif_float(s))
            .unwrap_or(90.0);
        Some(cell_from_parameters(a, b, c, alpha, beta, gamma)?)
    } else {
        None
    };

    let all_frac = sites.iter().all(|s| s.2);
    let mut numbers = Vec::new();
    let mut positions = Vec::new();

    if all_frac {
        let c = cell.ok_or_else(|| {
            StrucioError::parse("cif", name, "fractional coordinates require unit cell parameters")
        })?;
        let mut expanded: Vec<(i32, [f64; 3])> = Vec::new();
        if symops.is_empty() {
            for (z, f, _) in sites {
                expanded.push((z, f));
            }
        } else {
            for (z, f, _) in sites {
                for op in &symops {
                    let nf = [
                        wrap01(op.rot[0][0] * f[0] + op.rot[0][1] * f[1] + op.rot[0][2] * f[2] + op.trans[0]),
                        wrap01(op.rot[1][0] * f[0] + op.rot[1][1] * f[1] + op.rot[1][2] * f[2] + op.trans[1]),
                        wrap01(op.rot[2][0] * f[0] + op.rot[2][1] * f[1] + op.rot[2][2] * f[2] + op.trans[2]),
                    ];
                    let dup = expanded
                        .iter()
                        .any(|&(ez, ef)| ez == z && periodic_close(ef, nf, 1e-4));
                    if !dup {
                        expanded.push((z, nf));
                    }
                }
            }
        }
        let mut flat_frac = Vec::with_capacity(expanded.len() * 3);
        for (z, f) in expanded {
            numbers.push(z);
            flat_frac.extend_from_slice(&f);
        }
        positions = fractional_to_cartesian(&flat_frac, &c);
    } else {
        for (z, pos, _) in sites {
            numbers.push(z);
            positions.extend_from_slice(&pos);
        }
    }

    let mut frame = Frame::new(numbers, positions)?;
    frame.cell = cell;
    frame.pbc = [cell.is_some(); 3];
    if !name.is_empty() {
        frame
            .info
            .insert("cif_block".to_string(), MetaValue::String(name.to_string()));
    }
    Ok(Some(frame))
}

/// Parse one or more `data_` blocks from a CIF string.
pub fn parse_str(text: &str) -> Result<Vec<Frame>> {
    let mut blocks: Vec<(String, Vec<&str>)> = Vec::new();
    let mut cur_name = String::new();
    let mut cur_lines: Vec<&str> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data_") {
            if !cur_lines.is_empty() {
                blocks.push((std::mem::take(&mut cur_name), std::mem::take(&mut cur_lines)));
            }
            cur_name = trimmed[5..].to_string();
        } else {
            cur_lines.push(line);
        }
    }
    if !cur_lines.is_empty() {
        blocks.push((cur_name, cur_lines));
    }

    let mut frames = Vec::new();
    for (name, lines) in blocks {
        if let Some(frame) = parse_block(&name, &lines)? {
            frames.push(frame);
        }
    }
    if frames.is_empty() {
        return Err(StrucioError::parse("cif", "0", "no valid structure blocks found in CIF"));
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cif_with_symops_and_uncertainties() {
        let cif = r#"
data_nacl
_cell_length_a 5.640(2)
_cell_length_b 5.640
_cell_length_c 5.640
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
  'x, y, z'
  'x+1/2, y+1/2, z'
  'x+1/2, y, z+1/2'
  'x, y+1/2, z+1/2'
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
  Na Na1 0.0 0.0 0.0
  Cl Cl1 0.5 0.5 0.5
"#;
        let frames = parse_str(cif).unwrap();
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        assert_eq!(f.n_atoms(), 8);
        assert_eq!(f.numbers.iter().filter(|&&z| z == 11).count(), 4);
        assert_eq!(f.numbers.iter().filter(|&&z| z == 17).count(), 4);
        assert!((f.cell.unwrap()[0] - 5.640).abs() < 1e-12);
    }
}
