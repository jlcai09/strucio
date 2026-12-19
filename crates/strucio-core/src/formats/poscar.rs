//! VASP `POSCAR` / `CONTCAR` reader and writer.
//!
//! Supports VASP 4 & 5, positive/3-component/negative (target volume) scale factors,
//! Direct & Cartesian coordinates, and Selective Dynamics <-> `Constraint::FixScaled` roundtrips.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::elements::{number_for_bytes, symbol_for_number};
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::metrics::{cartesian_to_fractional, cell_volume, fractional_to_cartesian, inv3};
use crate::model::{Constraint, Frame, MetaValue};

/// Strip trailing `!` or `#` inline comment from a POSCAR line.
#[inline]
fn strip_comment(line: &str) -> &str {
    match line.find(['!', '#']) {
        Some(idx) => &line[..idx],
        None => line,
    }
}

/// Parse a chemical formula token sequence such as `Fe2O3` or `Cu O` into ordered element Zs.
fn parse_formula_elements(text: &str) -> Option<Vec<i32>> {
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        let bytes = tok.as_bytes();
        let mut i = 0;
        let mut found_in_tok = false;
        while i < bytes.len() {
            if !bytes[i].is_ascii_uppercase() {
                found_in_tok = false;
                break;
            }
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
            let sym = &tok[start..i];
            let z = match number_for_bytes(sym.as_bytes()) {
                Some(z) => z,
                None => {
                    found_in_tok = false;
                    break;
                }
            };
            // Skip optional stoichiometric digits or underscore suffix (e.g. `Fe_pv`)
            if i < bytes.len() && bytes[i] == b'_' {
                i = bytes.len();
            } else {
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
            }
            out.push(z);
            found_in_tok = true;
        }
        if !found_in_tok {
            return None;
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Parse a `POSCAR` / `CONTCAR` from bytes.
pub fn parse_bytes(data: &[u8]) -> Result<Frame> {
    let text = std::str::from_utf8(data)
        .map_err(|_| StrucioError::parse("poscar", "0", "input is not valid UTF-8"))?;
    let mut lines = text.lines();

    let comment = lines
        .next()
        .ok_or_else(|| StrucioError::parse("poscar", "1", "missing comment line"))?
        .trim_end();

    let scale_line = strip_comment(
        lines
            .next()
            .ok_or_else(|| StrucioError::parse("poscar", "2", "missing scaling factor line"))?,
    );
    let scale_toks: Vec<&str> = scale_line.split_whitespace().collect();
    if scale_toks.len() != 1 && scale_toks.len() != 3 {
        return Err(StrucioError::parse(
            "poscar",
            "2",
            format!("expected 1 or 3 scale factors, got {}", scale_toks.len()),
        ));
    }
    let mut scales = [1.0_f64; 3];
    let is_uniform_scale = scale_toks.len() == 1;
    let raw_scale_0 = parse_f64_bytes(scale_toks[0].as_bytes()).ok_or_else(|| {
        StrucioError::parse("poscar", "2", format!("invalid scale '{}'", scale_toks[0]))
    })?;
    if !raw_scale_0.is_finite() || raw_scale_0 == 0.0 {
        return Err(StrucioError::parse(
            "poscar",
            "2",
            format!("scale factor must be finite and non-zero, got {raw_scale_0}"),
        ));
    }
    if is_uniform_scale {
        scales = [raw_scale_0, raw_scale_0, raw_scale_0];
    } else {
        scales[0] = raw_scale_0;
        scales[1] = parse_f64_bytes(scale_toks[1].as_bytes())
            .ok_or_else(|| StrucioError::parse("poscar", "2", "invalid scale y"))?;
        scales[2] = parse_f64_bytes(scale_toks[2].as_bytes())
            .ok_or_else(|| StrucioError::parse("poscar", "2", "invalid scale z"))?;
        if scales.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(StrucioError::parse(
                "poscar",
                "2",
                "three-component scaling factors must be finite and strictly positive",
            ));
        }
    }

    let mut cell = [0.0_f64; 9];
    for row in 0..3 {
        let l = strip_comment(lines.next().ok_or_else(|| {
            StrucioError::parse("poscar", format!("{}", row + 3), "missing cell vector")
        })?);
        let toks: Vec<&str> = l.split_whitespace().collect();
        if toks.len() < 3 {
            return Err(StrucioError::parse(
                "poscar",
                format!("{}", row + 3),
                "cell vector line has fewer than 3 components",
            ));
        }
        for col in 0..3 {
            let v = parse_f64_bytes(toks[col].as_bytes()).ok_or_else(|| {
                StrucioError::parse(
                    "poscar",
                    format!("{}", row + 3),
                    format!("invalid cell float '{}'", toks[col]),
                )
            })?;
            if !v.is_finite() {
                return Err(StrucioError::parse(
                    "poscar",
                    format!("{}", row + 3),
                    "cell vector contains non-finite value",
                ));
            }
            cell[row * 3 + col] = v;
        }
    }

    // Apply scaling factor.
    // VASP specification: 3-component scaling factors scale Cartesian components (columns),
    // not lattice vectors (rows). Negative uniform scale sets target cell volume.
    let cart_scale: [f64; 3];
    if is_uniform_scale && raw_scale_0 < 0.0 {
        let target_vol = -raw_scale_0;
        let current_vol = cell_volume(&cell);
        if inv3(&cell).is_none() || current_vol == 0.0 {
            return Err(StrucioError::parse(
                "poscar",
                "2",
                "singular or zero-volume cell with negative scale",
            ));
        }
        let s = (target_vol / current_vol).cbrt();
        for v in &mut cell {
            *v *= s;
        }
        cart_scale = [s, s, s];
    } else {
        for row in 0..3 {
            for col in 0..3 {
                cell[row * 3 + col] *= scales[col];
            }
        }
        cart_scale = scales;
    }

    // Line 6: species (VASP 5+) OR counts (VASP 4)
    let line6 = strip_comment(
        lines
            .next()
            .ok_or_else(|| StrucioError::parse("poscar", "6", "missing species/counts line"))?,
    );
    let line6_toks: Vec<&str> = line6.split_whitespace().collect();
    if line6_toks.is_empty() {
        return Err(StrucioError::parse("poscar", "6", "empty species/counts line"));
    }

    let is_vasp4 = line6_toks.iter().all(|t| t.parse::<usize>().is_ok());
    let (species, counts): (Vec<i32>, Vec<usize>) = if is_vasp4 {
        let mut counts = Vec::with_capacity(line6_toks.len());
        for t in &line6_toks {
            counts.push(t.parse::<usize>().map_err(|_| {
                StrucioError::parse("poscar", "6", format!("invalid atom count '{t}'"))
            })?);
        }
        let comment_clean = strip_comment(comment).trim();
        let comment_toks: Vec<&str> = comment_clean.split_whitespace().collect();
        let species = if comment_toks.len() >= counts.len()
            && comment_toks[..counts.len()]
                .iter()
                .all(|t| number_for_bytes(t.split('_').next().unwrap_or(t).as_bytes()).is_some())
        {
            comment_toks[..counts.len()]
                .iter()
                .map(|t| number_for_bytes(t.split('_').next().unwrap_or(t).as_bytes()).unwrap())
                .collect()
        } else if let Some(parsed) = parse_formula_elements(comment_clean)
            && parsed.len() == counts.len()
        {
            parsed
        } else {
            return Err(StrucioError::parse(
                "poscar",
                "6",
                "VASP 4 POSCAR without unambiguous element symbols matching count length in comment",
            ));
        };
        (species, counts)
    } else {
        let mut species = Vec::with_capacity(line6_toks.len());
        for t in &line6_toks {
            let clean = t.split('_').next().unwrap_or(t);
            let z = number_for_bytes(clean.as_bytes()).ok_or_else(|| {
                StrucioError::parse("poscar", "6", format!("unknown element symbol '{t}'"))
            })?;
            species.push(z);
        }
        let counts_line = strip_comment(
            lines
                .next()
                .ok_or_else(|| StrucioError::parse("poscar", "7", "missing atom counts line"))?,
        );
        let counts_toks: Vec<&str> = counts_line.split_whitespace().collect();
        if counts_toks.len() != species.len() {
            return Err(StrucioError::parse(
                "poscar",
                "7",
                format!(
                    "atom counts ({}) do not match species count ({})",
                    counts_toks.len(),
                    species.len()
                ),
            ));
        }
        let mut counts = Vec::with_capacity(counts_toks.len());
        for t in &counts_toks {
            let c = t.parse::<usize>().map_err(|_| {
                StrucioError::parse("poscar", "7", format!("invalid atom count '{t}'"))
            })?;
            counts.push(c);
        }
        (species, counts)
    };

    // Checked sum & plausibility bound against input byte length (each atom line >= 5 bytes).
    let mut n_atoms: usize = 0;
    for &c in &counts {
        n_atoms = n_atoms.checked_add(c).ok_or_else(|| {
            StrucioError::parse("poscar", "counts", "total atom count overflows usize")
        })?;
    }
    if n_atoms > data.len() / 5 + 1 {
        return Err(StrucioError::parse(
            "poscar",
            "counts",
            format!(
                "declared atom count ({n_atoms}) exceeds input size ({} bytes)",
                data.len()
            ),
        ));
    }

    let n3 = n_atoms.checked_mul(3).ok_or_else(|| {
        StrucioError::parse("poscar", "counts", "coordinate count overflows usize")
    })?;

    let mut numbers = Vec::new();
    numbers
        .try_reserve_exact(n_atoms)
        .map_err(|_| StrucioError::parse("poscar", "counts", "allocation failed for species"))?;
    for (z, cnt) in species.into_iter().zip(counts.into_iter()) {
        numbers.extend(std::iter::repeat_n(z, cnt));
    }

    // Optional `Selective dynamics`
    let mut next_line = strip_comment(
        lines
            .next()
            .ok_or_else(|| StrucioError::parse("poscar", "mode", "missing coordinate mode line"))?,
    )
    .trim();
    let mut selective_dynamics = false;
    if let Some(first) = next_line.chars().next()
        && (first == 's' || first == 'S')
    {
        selective_dynamics = true;
        next_line = strip_comment(lines.next().ok_or_else(|| {
            StrucioError::parse(
                "poscar",
                "mode",
                "missing coordinate mode after Selective dynamics",
            )
        })?)
        .trim();
    }

    let first_mode = next_line.chars().next().unwrap_or(' ');
    let is_direct = match first_mode {
        'd' | 'D' => true,
        'c' | 'C' | 'k' | 'K' => false,
        other => {
            return Err(StrucioError::parse(
                "poscar",
                "mode",
                format!("unknown coordinate mode '{other}' (expected Direct/Cartesian)"),
            ));
        }
    };

    let mut raw_coords = Vec::new();
    raw_coords.try_reserve_exact(n3).map_err(|_| {
        StrucioError::parse("poscar", "coords", "allocation failed for coordinates")
    })?;
    let mut fixed_all = Vec::new();
    let mut partial_constraints = Vec::new();

    for i in 0..n_atoms {
        let l = strip_comment(lines.next().ok_or_else(|| {
            StrucioError::parse(
                "poscar",
                format!("atom {i}"),
                format!("unexpected EOF: expected {n_atoms} coordinates"),
            )
        })?);
        let toks: Vec<&str> = l.split_whitespace().collect();
        if toks.len() < 3 {
            return Err(StrucioError::parse(
                "poscar",
                format!("atom {i}"),
                "coordinate line has fewer than 3 components",
            ));
        }
        for k in 0..3 {
            let v = parse_f64_bytes(toks[k].as_bytes()).ok_or_else(|| {
                StrucioError::parse(
                    "poscar",
                    format!("atom {i}"),
                    format!("invalid coordinate '{}'", toks[k]),
                )
            })?;
            if !v.is_finite() {
                return Err(StrucioError::parse(
                    "poscar",
                    format!("atom {i}"),
                    "coordinate contains non-finite value",
                ));
            }
            raw_coords.push(v);
        }
        if selective_dynamics {
            if toks.len() < 6 {
                return Err(StrucioError::parse(
                    "poscar",
                    format!("atom {i}"),
                    "Selective dynamics enabled but missing 3 T/F flags",
                ));
            }
            let mut fixed_mask = [false; 3];
            for k in 0..3 {
                fixed_mask[k] = match toks[3 + k] {
                    "T" | "t" => false,
                    "F" | "f" => true,
                    other => {
                        return Err(StrucioError::parse(
                            "poscar",
                            format!("atom {i}"),
                            format!("invalid Selective dynamics flag '{other}' (expected T/F)"),
                        ));
                    }
                };
            }
            if fixed_mask == [true, true, true] {
                let idx = u32::try_from(i).map_err(|_| {
                    StrucioError::parse("poscar", format!("atom {i}"), "atom index exceeds u32")
                })?;
                fixed_all.push(idx);
            } else if fixed_mask[0] || fixed_mask[1] || fixed_mask[2] {
                // Per VASP specification, Selective Dynamics flags always refer to
                // fractional/lattice-vector directions, even when coordinates are Cartesian.
                let idx = u32::try_from(i).map_err(|_| {
                    StrucioError::parse("poscar", format!("atom {i}"), "atom index exceeds u32")
                })?;
                partial_constraints.push(Constraint::FixScaled {
                    index: idx,
                    mask: fixed_mask,
                });
            }
        }
    }

    let positions = if is_direct {
        fractional_to_cartesian(&raw_coords, &cell)
    } else {
        for i in 0..n_atoms {
            for k in 0..3 {
                raw_coords[i * 3 + k] *= cart_scale[k];
            }
        }
        raw_coords
    };

    let mut constraints = Vec::new();
    if !fixed_all.is_empty() {
        constraints.push(Constraint::FixAtoms { indices: fixed_all });
    }
    constraints.extend(partial_constraints);

    let mut info = std::collections::BTreeMap::new();
    if !comment.is_empty() {
        info.insert("comment".to_string(), MetaValue::String(comment.to_string()));
    }

    let frame = Frame {
        numbers,
        positions,
        cell: Some(cell),
        pbc: [true, true, true],
        constraints,
        info,
        ..Default::default()
    };
    frame.validate()?;
    Ok(frame)
}

pub fn read_path(path: impl AsRef<Path>) -> Result<Frame> {
    let path = path.as_ref();
    let mut f = File::open(path).map_err(|e| StrucioError::io(path, e))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .map_err(|e| StrucioError::io(path, e))?;
    parse_bytes(&buf)
}

fn group_species_runs(numbers: &[i32]) -> Vec<(i32, usize)> {
    let mut runs: Vec<(i32, usize)> = Vec::new();
    for &z in numbers {
        if let Some(last) = runs.last_mut()
            && last.0 == z
        {
            last.1 += 1;
            continue;
        }
        runs.push((z, 1));
    }
    runs
}

/// Format a `Frame` as VASP 5 `POSCAR` into `out`.
/// Rejects missing, non-finite, or singular cells and unrepresentable partial `FixCartesian` constraints.
pub fn format_frame_into(frame: &Frame, direct: bool, out: &mut Vec<u8>) -> Result<()> {
    use std::fmt::Write as _;
    frame.validate()?;

    let cell = frame.cell.ok_or_else(|| {
        StrucioError::InvalidData("POSCAR export requires a lattice cell".to_string())
    })?;
    if inv3(&cell).is_none() {
        return Err(StrucioError::InvalidData(
            "POSCAR export requires a non-singular finite lattice cell".to_string(),
        ));
    }

    let sd_mask = frame.fractional_fix_mask()?;
    let coords = if direct {
        cartesian_to_fractional(&frame.positions, &cell).ok_or_else(|| {
            StrucioError::InvalidData("failed to convert coordinates to fractional".to_string())
        })?
    } else {
        frame.positions.clone()
    };

    let est_cap = frame
        .n_atoms()
        .checked_mul(72)
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| StrucioError::InvalidData("POSCAR buffer size overflow".to_string()))?;
    let mut s = String::new();
    s.try_reserve(est_cap)
        .map_err(|_| StrucioError::InvalidData("POSCAR buffer allocation failed".to_string()))?;

    let runs = group_species_runs(&frame.numbers);
    let comment = match frame.info.get("comment") {
        Some(MetaValue::String(c)) if !c.contains(['\n', '\r']) && !c.is_empty() => c.clone(),
        _ => runs
            .iter()
            .map(|(z, _)| symbol_for_number(*z))
            .collect::<Vec<_>>()
            .join(" "),
    };
    writeln!(s, "{comment}").unwrap();
    writeln!(s, "1.0000000000000000").unwrap();

    for row in 0..3 {
        writeln!(
            s,
            " {:21.16} {:21.16} {:21.16}",
            cell[row * 3],
            cell[row * 3 + 1],
            cell[row * 3 + 2]
        )
        .unwrap();
    }

    for (i, (z, _)) in runs.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(symbol_for_number(*z));
    }
    s.push('\n');
    for (i, (_, cnt)) in runs.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        write!(s, "{cnt}").unwrap();
    }
    s.push('\n');

    if sd_mask.is_some() {
        writeln!(s, "Selective dynamics").unwrap();
    }
    writeln!(s, "{}", if direct { "Direct" } else { "Cartesian" }).unwrap();

    for i in 0..frame.n_atoms() {
        write!(
            s,
            " {:19.16} {:19.16} {:19.16}",
            coords[i * 3],
            coords[i * 3 + 1],
            coords[i * 3 + 2]
        )
        .unwrap();
        if let Some(ref mask) = sd_mask {
            let m = mask[i];
            write!(
                s,
                " {} {} {}",
                if m[0] { 'T' } else { 'F' },
                if m[1] { 'T' } else { 'F' },
                if m[2] { 'T' } else { 'F' }
            )
            .unwrap();
        }
        s.push('\n');
    }

    out.extend_from_slice(s.as_bytes());
    Ok(())
}

pub fn write_frame<W: Write>(frame: &Frame, direct: bool, writer: &mut W) -> Result<()> {
    let mut buf = Vec::new();
    format_frame_into(frame, direct, &mut buf)?;
    writer.write_all(&buf).map_err(StrucioError::io_plain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_poscar_with_selective_dynamics_and_neg_scale() {
        let poscar = "\
Cu slab
-16.0
  2.0 0.0 0.0
  0.0 2.0 0.0
  0.0 0.0 2.0
Cu O
2 1
Selective dynamics
Direct
  0.0 0.0 0.0 F F F
  0.5 0.5 0.25 T T F
  0.5 0.5 0.75 T T T
";
        let frame = parse_bytes(poscar.as_bytes()).unwrap();
        assert_eq!(frame.n_atoms(), 3);
        assert_eq!(frame.numbers, vec![29, 29, 8]);
        let vol = cell_volume(&frame.cell.unwrap());
        assert!((vol - 16.0).abs() < 1e-12);
        assert_eq!(frame.fixed_indices(), vec![0]);

        let mut buf = Vec::new();
        format_frame_into(&frame, true, &mut buf).unwrap();
        let back = parse_bytes(&buf).unwrap();
        assert_eq!(back.numbers, frame.numbers);
        assert_eq!(back.fixed_indices(), vec![0]);
        assert_eq!(
            back.fractional_fix_mask().unwrap(),
            frame.fractional_fix_mask().unwrap()
        );
        for (a, b) in back.positions.iter().zip(frame.positions.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn skew_cell_three_component_scale_scales_columns() {
        let poscar = "\
skew test
2.0 3.0 4.0
  1.0 1.0 0.0
  0.0 2.0 1.0
  0.0 0.0 1.0
Si
1
Cartesian
  0.5 0.5 0.25
";
        let frame = parse_bytes(poscar.as_bytes()).unwrap();
        assert_eq!(
            frame.cell.unwrap(),
            [2.0, 3.0, 0.0, 0.0, 6.0, 4.0, 0.0, 0.0, 4.0]
        );
        assert_eq!(frame.positions, vec![1.0, 1.5, 1.0]);
    }

    #[test]
    fn cartesian_selective_dynamics_stays_fix_scaled_and_rejects_missing_flags() {
        let poscar = "\
skew sd
1.0
  2.0 1.0 0.0
  0.0 2.0 0.0
  0.0 0.0 5.0
Cu
1
Selective dynamics
Cartesian
  0.1 0.2 0.3 T T F
";
        let frame = parse_bytes(poscar.as_bytes()).unwrap();
        assert!(matches!(
            frame.constraints.as_slice(),
            [Constraint::FixScaled {
                index: 0,
                mask: [false, false, true]
            }]
        ));
        // Cannot silently serialize partial FixScaled as Cartesian move_mask
        assert!(frame.cartesian_fix_mask().is_err());

        let missing_flags = "\
bad sd
1.0
  2.0 0.0 0.0
  0.0 2.0 0.0
  0.0 0.0 2.0
Cu
1
Selective dynamics
Direct
  0.1 0.2 0.3
";
        assert!(parse_bytes(missing_flags.as_bytes()).is_err());
    }

    #[test]
    fn vasp4_formula_and_inline_comments() {
        let vasp4 = "\
Fe2O3 ! oxide cell
1.0
  5.0 0.0 0.0
  0.0 5.0 0.0
  0.0 0.0 5.0
  1 1 ! counts
Direct
  0.0 0.0 0.0
  0.5 0.5 0.5
";
        let frame = parse_bytes(vasp4.as_bytes()).unwrap();
        assert_eq!(frame.numbers, vec![26, 8]);
    }

    #[test]
    fn reject_corrupt_counts_and_invalid_write_cell() {
        let huge = "huge\n1.0\n1 0 0\n0 1 0\n0 0 1\nH\n999999999\nDirect\n0 0 0\n";
        assert!(parse_bytes(huge.as_bytes()).is_err());

        let no_cell = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        let mut out = Vec::new();
        assert!(format_frame_into(&no_cell, true, &mut out).is_err());
    }
}
