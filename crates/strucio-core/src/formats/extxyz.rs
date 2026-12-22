//! Fast `XYZ` / `extxyz` parser, O(1) indexer, and formatter.
//!
//! Hot path uses `memchr` for SIMD newline scanning and `fast-float2` with
//! zero-allocation Fortran `D`/`d` exponent support on `&[u8]` slices.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use memchr::{memchr, memchr2};

use crate::elements::{number_for_bytes, symbol_for_number};
use crate::error::{Result, StrucioError};
use crate::io::{CancelToken, ParseWarning, ScanReport, read_at_exact};
use crate::model::{ArrayData, Constraint, FormatKind, Frame, MetaValue};

/// Parse an ASCII float token, accepting Fortran `D`/`d` exponents.
#[inline]
pub fn parse_f64_bytes(tok: &[u8]) -> Option<f64> {
    if memchr2(b'd', b'D', tok).is_none() {
        fast_float2::parse(tok).ok()
    } else if tok.len() <= 64 {
        let mut buf = [0u8; 64];
        for (i, &b) in tok.iter().enumerate() {
            buf[i] = if b == b'd' || b == b'D' { b'e' } else { b };
        }
        fast_float2::parse(&buf[..tok.len()]).ok()
    } else {
        let owned: Vec<u8> = tok
            .iter()
            .map(|&b| if b == b'd' || b == b'D' { b'e' } else { b })
            .collect();
        fast_float2::parse(&owned).ok()
    }
}

#[inline]
fn parse_i64_bytes(tok: &[u8]) -> Option<i64> {
    let s = std::str::from_utf8(tok).ok()?;
    s.parse::<i64>().ok()
}

#[inline]
fn parse_bool_bytes(tok: &[u8]) -> Option<bool> {
    match tok {
        b"T" | b"t" | b"True" | b"true" | b"TRUE" => Some(true),
        b"F" | b"f" | b"False" | b"false" | b"FALSE" => Some(false),
        _ => None,
    }
}

#[inline]
fn trim_ascii(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if first.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if last.is_ascii_whitespace() {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

/// Tokenize an atom row supporting optional double/single quotes with backslash escapes.
fn split_atom_tokens(line: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    let mut i = 0;
    let len = line.len();
    while i < len {
        while i < len && line[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        if line[i] == b'"' || line[i] == b'\'' {
            let quote = line[i];
            i += 1;
            let mut tok = Vec::new();
            let mut closed = false;
            while i < len {
                let b = line[i];
                if b == b'\\' && i + 1 < len {
                    let next = line[i + 1];
                    if next == quote || next == b'\\' {
                        tok.push(next);
                        i += 2;
                        continue;
                    }
                }
                if b == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                tok.push(b);
                i += 1;
            }
            if !closed {
                return Err(StrucioError::parse("extxyz", "row", "unterminated quote in atom row"));
            }
            out.push(tok);
        } else {
            let start = i;
            while i < len && !line[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(line[start..i].to_vec());
        }
    }
    Ok(out)
}

#[inline]
fn split_ascii_ws(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = line;
    std::iter::from_fn(move || {
        while let Some(&b) = rest.first() {
            if b.is_ascii_whitespace() {
                rest = &rest[1..];
            } else {
                break;
            }
        }
        if rest.is_empty() {
            return None;
        }
        let mut end = 0;
        while end < rest.len() && !rest[end].is_ascii_whitespace() {
            end += 1;
        }
        let tok = &rest[..end];
        rest = &rest[end..];
        Some(tok)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PropType {
    Str,
    Real,
    Int,
    Bool,
}

#[derive(Debug, Clone)]
struct PropertySpec {
    name: String,
    kind: PropType,
    cols: usize,
}

fn parse_properties_spec(spec: &str) -> Result<Vec<PropertySpec>> {
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.is_empty() || parts.len() % 3 != 0 {
        return Err(StrucioError::parse(
            "extxyz",
            "Properties",
            format!("invalid Properties specification '{spec}'"),
        ));
    }
    let mut out = Vec::with_capacity(parts.len() / 3);
    for triple in parts.chunks_exact(3) {
        let name = triple[0].to_string();
        let kind = match triple[1] {
            "S" => PropType::Str,
            "R" => PropType::Real,
            "I" => PropType::Int,
            "L" => PropType::Bool,
            other => {
                return Err(StrucioError::parse(
                    "extxyz",
                    "Properties",
                    format!("unknown property type '{other}' for '{name}'"),
                ));
            }
        };
        let cols = triple[2].parse::<usize>().map_err(|_| {
            StrucioError::parse(
                "extxyz",
                "Properties",
                format!("invalid column count '{}' for '{name}'", triple[2]),
            )
        })?;
        if cols == 0 {
            return Err(StrucioError::parse(
                "extxyz",
                "Properties",
                format!("column count must be >= 1 for '{name}'"),
            ));
        }
        out.push(PropertySpec { name, kind, cols });
    }
    Ok(out)
}

/// Parse extxyz `key=value` header string supporting single/double quotes and backslash escapes.
/// Standalone tokens without `=` are skipped WITHOUT consuming the following key-value token.
/// Returns `(kvs_with_quoted_flag, is_extxyz)`. Rejects unterminated quoted values.
fn parse_comment_kv(comment: &str) -> Result<(Vec<(String, String, bool)>, bool)> {
    let bytes = comment.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut kvs = Vec::new();
    let mut is_extxyz = false;

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        // Key stops at whitespace OR '='.
        let key_start = i;
        while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let key = &comment[key_start..i];
        // Allow optional whitespace before '=' only if the next non-ws char IS '='.
        let mut eq_pos = i;
        while eq_pos < len && bytes[eq_pos].is_ascii_whitespace() {
            eq_pos += 1;
        }
        if eq_pos >= len || bytes[eq_pos] != b'=' {
            // Standalone token without '=' — leave `i` right after this word so the next token is preserved.
            continue;
        }
        i = eq_pos + 1; // skip '='
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            return Err(StrucioError::parse(
                "extxyz",
                "comment",
                format!("missing value for header key '{key}'"),
            ));
        }
        let (val, was_quoted) = if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            i += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < len {
                let b = bytes[i];
                if b == b'\\' && i + 1 < len {
                    let next = bytes[i + 1];
                    if next == quote || next == b'\\' {
                        buf.push(next as char);
                        i += 2;
                        continue;
                    }
                }
                if b == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                let ch = comment[i..].chars().next().unwrap();
                buf.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err(StrucioError::parse(
                    "extxyz",
                    "comment",
                    format!("unterminated quoted value for header key '{key}'"),
                ));
            }
            (buf, true)
        } else {
            let val_start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let raw = &comment[val_start..i];
            if raw.contains('=') {
                return Err(StrucioError::parse(
                    "extxyz",
                    "comment",
                    format!("empty or unquoted '=' value for header key '{key}'"),
                ));
            }
            (raw.to_string(), false)
        };

        if key.eq_ignore_ascii_case("lattice") || key.eq_ignore_ascii_case("properties") {
            is_extxyz = true;
        }
        kvs.push((key.to_string(), val, was_quoted));
    }

    Ok((kvs, is_extxyz))
}

/// Shared extxyz header detection used by both scanner and parser.
#[inline]
pub fn is_extxyz_comment(comment: &str) -> bool {
    parse_comment_kv(comment).map(|(_, flag)| flag).unwrap_or(false)
}

fn parse_matrix_value(trimmed: &str) -> Option<MetaValue> {
    if !(trimmed.starts_with('[') && trimmed.ends_with(']')) {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let rows_val = parsed.as_array()?;
    let rows = rows_val.len();
    if rows == 0 {
        return None;
    }
    let mut cols: Option<usize> = None;
    let mut data = Vec::new();
    for row in rows_val {
        let items = row.as_array()?;
        let row_len = items.len();
        if row_len == 0 {
            return None;
        }
        match cols {
            None => cols = Some(row_len),
            Some(c) if c != row_len => return None,
            Some(_) => {}
        }
        for item in items {
            let v = item.as_f64()?;
            if !v.is_finite() {
                return None;
            }
            data.push(v);
        }
    }
    Some(MetaValue::Matrix {
        rows,
        cols: cols?,
        data,
    })
}

fn parse_meta_value(raw: &str) -> MetaValue {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return MetaValue::String(String::new());
    }
    // Check numeric types before boolean so integers `0`/`1` keep their type.
    if let Ok(iv) = trimmed.parse::<i64>() {
        return MetaValue::Int(iv);
    }
    if let Some(fv) = parse_f64_bytes(trimmed.as_bytes()) {
        return MetaValue::Float(fv);
    }
    if let Some(b) = parse_bool_bytes(trimmed.as_bytes()) {
        return MetaValue::Bool(b);
    }
    if let Some(m) = parse_matrix_value(trimmed) {
        return m;
    }
    if trimmed.contains(' ') || trimmed.contains('\t') {
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if toks.len() > 1 {
            let mut ints = Vec::with_capacity(toks.len());
            let mut all_int = true;
            for t in &toks {
                if let Ok(v) = t.parse::<i64>() {
                    ints.push(v);
                } else {
                    all_int = false;
                    break;
                }
            }
            if all_int {
                return MetaValue::IntVec(ints);
            }
            let mut floats = Vec::with_capacity(toks.len());
            let mut all_float = true;
            for t in &toks {
                if let Some(v) = parse_f64_bytes(t.as_bytes()) {
                    floats.push(v);
                } else {
                    all_float = false;
                    break;
                }
            }
            if all_float {
                return MetaValue::FloatVec(floats);
            }
        }
    }
    MetaValue::String(raw.to_string())
}

fn parse_stress_voigt(raw: &str) -> Result<[f64; 6]> {
    let mut vals = Vec::with_capacity(9);
    for t in raw.split_whitespace() {
        let v = parse_f64_bytes(t.as_bytes()).ok_or_else(|| {
            StrucioError::parse("extxyz", "stress", format!("invalid float '{t}'"))
        })?;
        if !v.is_finite() {
            return Err(StrucioError::parse("extxyz", "stress", "non-finite stress value"));
        }
        vals.push(v);
    }
    match vals.len() {
        6 => Ok([vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]]),
        9 => {
            let max_abs = vals.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
            let tol = 1e-6 * max_abs.max(1.0);
            if (vals[1] - vals[3]).abs() > tol
                || (vals[2] - vals[6]).abs() > tol
                || (vals[5] - vals[7]).abs() > tol
            {
                return Err(StrucioError::parse(
                    "extxyz",
                    "stress",
                    "9-component stress tensor is asymmetric",
                ));
            }
            Ok([
                vals[0],
                vals[4],
                vals[8],
                0.5 * (vals[5] + vals[7]),
                0.5 * (vals[2] + vals[6]),
                0.5 * (vals[1] + vals[3]),
            ])
        }
        other => Err(StrucioError::parse(
            "extxyz",
            "stress",
            format!("expected 6 or 9 stress components, got {other}"),
        )),
    }
}

fn parse_pbc_value(raw: &str) -> Result<[bool; 3]> {
    let toks: Vec<&str> = raw.split_whitespace().collect();
    if toks.len() != 3 {
        return Err(StrucioError::parse(
            "extxyz",
            "pbc",
            format!("expected 3 pbc flags, got {}", toks.len()),
        ));
    }
    let parse_flag = |t: &str| -> Result<bool> {
        match t {
            "T" | "t" | "True" | "true" | "TRUE" | "1" => Ok(true),
            "F" | "f" | "False" | "false" | "FALSE" | "0" => Ok(false),
            _ => Err(StrucioError::parse(
                "extxyz",
                "pbc",
                format!("invalid pbc flag '{t}'"),
            )),
        }
    };
    Ok([
        parse_flag(toks[0])?,
        parse_flag(toks[1])?,
        parse_flag(toks[2])?,
    ])
}

fn parse_lattice(raw: &str) -> Result<[f64; 9]> {
    let mut out = [0.0_f64; 9];
    let mut count = 0;
    for t in raw.split_whitespace() {
        if count >= 9 {
            return Err(StrucioError::parse(
                "extxyz",
                "Lattice",
                "expected exactly 9 lattice components",
            ));
        }
        let v = parse_f64_bytes(t.as_bytes()).ok_or_else(|| {
            StrucioError::parse("extxyz", "Lattice", format!("invalid float '{t}'"))
        })?;
        if !v.is_finite() {
            return Err(StrucioError::parse(
                "extxyz",
                "Lattice",
                "lattice contains non-finite value",
            ));
        }
        out[count] = v;
        count += 1;
    }
    if count == 9 {
        Ok(out)
    } else {
        Err(StrucioError::parse(
            "extxyz",
            "Lattice",
            format!("expected 9 lattice components, got {count}"),
        ))
    }
}

fn next_line<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    if *pos >= buf.len() {
        return None;
    }
    let slice = &buf[*pos..];
    match memchr(b'\n', slice) {
        Some(rel) => {
            *pos += rel + 1;
            let mut line = &slice[..rel];
            if line.ends_with(b"\r") {
                line = &line[..line.len() - 1];
            }
            Some(line)
        }
        None => {
            *pos = buf.len();
            let mut line = slice;
            if line.ends_with(b"\r") {
                line = &line[..line.len() - 1];
            }
            Some(line)
        }
    }
}

/// Extract plain-XYZ fallback `energy=`/`energy:` from comment string.
fn extract_plain_energy(comment: &str) -> Option<f64> {
    let lower = comment.to_ascii_lowercase();
    for key in ["energy", "e"] {
        let mut search_from = 0;
        while let Some(rel) = lower[search_from..].find(key) {
            let start = search_from + rel;
            let before_ok = start == 0
                || (!lower.as_bytes()[start - 1].is_ascii_alphanumeric()
                    && lower.as_bytes()[start - 1] != b'_');
            let after_key = start + key.len();
            search_from = after_key;
            if !before_ok {
                continue;
            }
            let rest = comment[after_key..].trim_start();
            if let Some(after_sep) = rest.strip_prefix('=').or_else(|| rest.strip_prefix(':')) {
                let num_tok = after_sep
                    .trim_start()
                    .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')
                    .next()
                    .unwrap_or("");
                if let Some(v) = parse_f64_bytes(num_tok.as_bytes())
                    && v.is_finite()
                {
                    return Some(v);
                }
            }
        }
    }
    None
}

#[inline]
fn validate_atomic_number(z: i64, ctx: &str) -> Result<i32> {
    let zi = i32::try_from(z).map_err(|_| StrucioError::parse("extxyz", ctx, "Z overflows i32"))?;
    if !(0..=118).contains(&zi) {
        return Err(StrucioError::parse(
            "extxyz",
            ctx,
            format!("atomic number {zi} outside valid range 0..=118"),
        ));
    }
    Ok(zi)
}

/// Parse a single XYZ / extxyz frame from a byte slice containing the full frame.
pub fn parse_frame_bytes(data: &[u8]) -> Result<Frame> {
    let mut pos = 0usize;
    let count_line = loop {
        match next_line(data, &mut pos) {
            Some(l) if trim_ascii(l).is_empty() => continue,
            Some(l) => break trim_ascii(l),
            None => {
                return Err(StrucioError::parse("extxyz", "0", "empty frame"));
            }
        }
    };
    let n_atoms_i64 = parse_i64_bytes(count_line)
        .filter(|&v| v >= 0)
        .ok_or_else(|| {
            StrucioError::parse(
                "extxyz",
                "header",
                format!("invalid atom count '{}'", String::from_utf8_lossy(count_line)),
            )
        })?;
    let n_atoms = usize::try_from(n_atoms_i64).map_err(|_| {
        StrucioError::parse("extxyz", "header", "atom count overflows usize")
    })?;

    let remaining = data.len().saturating_sub(pos);
    // Bound atom count against remaining input bytes to prevent corrupt-file OOM.
    if n_atoms > remaining / 2 + 1 {
        return Err(StrucioError::parse(
            "extxyz",
            "header",
            format!("declared atom count ({n_atoms}) exceeds frame byte length ({remaining})"),
        ));
    }

    let comment_bytes = next_line(data, &mut pos)
        .ok_or_else(|| StrucioError::parse("extxyz", "comment", "missing comment line"))?;
    let comment = std::str::from_utf8(comment_bytes).map_err(|_| {
        StrucioError::parse("extxyz", "comment", "comment header is not valid UTF-8")
    })?;
    let (kvs, is_extxyz) = parse_comment_kv(comment)?;

    let mut cell: Option<[f64; 9]> = None;
    let mut pbc: Option<[bool; 3]> = None;
    let mut energy: Option<f64> = None;
    let mut free_energy: Option<f64> = None;
    let mut stress: Option<[f64; 6]> = None;
    let mut props: Option<Vec<PropertySpec>> = None;
    let mut fallback_energy: Option<f64> = None;
    let mut info: BTreeMap<String, MetaValue> = BTreeMap::new();

    for (k, v, was_quoted) in kvs {
        if k.eq_ignore_ascii_case("lattice") {
            cell = Some(parse_lattice(&v)?);
        } else if k.eq_ignore_ascii_case("pbc") {
            pbc = Some(parse_pbc_value(&v)?);
        } else if k.eq_ignore_ascii_case("properties") {
            props = Some(parse_properties_spec(&v)?);
        } else if k.eq_ignore_ascii_case("energy") {
            if let Some(ev) = parse_f64_bytes(v.as_bytes()) {
                energy = Some(ev);
            } else if was_quoted {
                info.insert(k, MetaValue::String(v));
            } else {
                info.insert(k, parse_meta_value(&v));
            }
        } else if k.eq_ignore_ascii_case("free_energy") {
            if let Some(ev) = parse_f64_bytes(v.as_bytes()) {
                free_energy = Some(ev);
            } else if was_quoted {
                info.insert(k, MetaValue::String(v));
            } else {
                info.insert(k, parse_meta_value(&v));
            }
        } else if k.eq_ignore_ascii_case("stress") {
            stress = Some(parse_stress_voigt(&v)?);
        } else if !is_extxyz && k.eq_ignore_ascii_case("e") {
            if let Some(ev) = parse_f64_bytes(v.as_bytes()) {
                energy = Some(ev);
            }
        } else if was_quoted {
            if fallback_energy.is_none()
                && (k.eq_ignore_ascii_case("ref_energy") || k.eq_ignore_ascii_case("dft_energy"))
                && let Some(ev) = parse_f64_bytes(v.as_bytes())
            {
                fallback_energy = Some(ev);
            }
            let parsed = parse_meta_value(&v);
            match parsed {
                MetaValue::IntVec(_) | MetaValue::FloatVec(_) | MetaValue::Matrix { .. } => {
                    info.insert(k, parsed);
                }
                _ => {
                    info.insert(k, MetaValue::String(v));
                }
            }
        } else {
            if fallback_energy.is_none()
                && (k.eq_ignore_ascii_case("ref_energy") || k.eq_ignore_ascii_case("dft_energy"))
                && let Some(ev) = parse_f64_bytes(v.as_bytes())
            {
                fallback_energy = Some(ev);
            }
            info.insert(k, parse_meta_value(&v));
        }
    }

    if energy.is_none() && free_energy.is_none() {
        energy = fallback_energy;
    }
    if energy.is_none() && !is_extxyz {
        energy = extract_plain_energy(comment);
    }

    let final_pbc = pbc.unwrap_or(if cell.is_some() {
        [true, true, true]
    } else {
        [false, false, false]
    });

    let has_explicit_props = props.is_some();

    let prop_specs = props.unwrap_or_else(|| {
        vec![
            PropertySpec {
                name: "species".to_string(),
                kind: PropType::Str,
                cols: 1,
            },
            PropertySpec {
                name: "pos".to_string(),
                kind: PropType::Real,
                cols: 3,
            },
        ]
    });

    let mut total_cols: usize = 0;
    for p in &prop_specs {
        total_cols = total_cols.checked_add(p.cols).ok_or_else(|| {
            StrucioError::parse("extxyz", "Properties", "property column count overflow")
        })?;
    }
    let body_remaining = data.len().saturating_sub(pos);
    let min_cells = n_atoms.checked_mul(total_cols).ok_or_else(|| {
        StrucioError::parse("extxyz", "Properties", "atom * column count overflow")
    })?;
    if min_cells > body_remaining + 1 {
        return Err(StrucioError::parse(
            "extxyz",
            "Properties",
            format!("declared table size ({n_atoms}x{total_cols}) exceeds remaining frame bytes ({body_remaining})"),
        ));
    }

    let n3 = n_atoms.checked_mul(3).ok_or_else(|| {
        StrucioError::parse("extxyz", "header", "coordinate count overflow")
    })?;

    let mut has_numbers_col = false;
    let mut has_species_col = false;
    let mut has_str_col = false;
    let mut forces: Option<Vec<f64>> = None;
    let mut velocities: Option<Vec<f64>> = None;
    let mut momenta: Option<Vec<f64>> = None;
    let mut magmoms: Option<Vec<f64>> = None;
    let mut charges: Option<Vec<f64>> = None;
    let mut tags: Option<Vec<i32>> = None;
    let mut masses: Option<Vec<f64>> = None;
    let mut move_mask_cols: Option<(usize, Vec<bool>)> = None;
    let mut extra_arrays: Vec<(usize, ArrayData)> = Vec::new();
    let mut extra_names: Vec<String> = Vec::new();

    let forces_prop_idx = prop_specs
        .iter()
        .position(|p| matches!((p.name.as_str(), p.kind, p.cols), ("forces" | "force", PropType::Real, 3)))
        .or_else(|| {
            prop_specs.iter().position(|p| {
                if p.kind != PropType::Real || p.cols != 3 {
                    return false;
                }
                let lower = p.name.to_ascii_lowercase();
                lower == "forces"
                    || lower == "force"
                    || lower.ends_with("_forces")
                    || lower.ends_with("_force")
            })
        });

    for (idx, p) in prop_specs.iter().enumerate() {
        let cap = n_atoms.checked_mul(p.cols).ok_or_else(|| {
            StrucioError::parse("extxyz", "Properties", "array capacity overflow")
        })?;
        match (p.name.as_str(), p.kind, p.cols) {
            ("species", PropType::Str, 1) => has_species_col = true,
            ("Z", PropType::Int, 1) => has_numbers_col = true,
            ("pos", PropType::Real, 3) => {}
            _ if Some(idx) == forces_prop_idx => {
                let mut v = Vec::new();
                v.try_reserve_exact(n3).map_err(|_| StrucioError::parse("extxyz", "forces", "allocation failed"))?;
                forces = Some(v);
            }
            ("velo" | "velocities", PropType::Real, 3) => {
                let mut v = Vec::new();
                v.try_reserve_exact(n3).map_err(|_| StrucioError::parse("extxyz", "velo", "allocation failed"))?;
                velocities = Some(v);
            }
            ("momenta", PropType::Real, 3) => {
                let mut v = Vec::new();
                v.try_reserve_exact(n3).map_err(|_| StrucioError::parse("extxyz", "momenta", "allocation failed"))?;
                momenta = Some(v);
            }
            ("initial_magmoms" | "magmoms" | "magmom", PropType::Real, 1) => {
                let mut v = Vec::new();
                v.try_reserve_exact(n_atoms).map_err(|_| StrucioError::parse("extxyz", "magmoms", "allocation failed"))?;
                magmoms = Some(v);
            }
            ("initial_charges" | "charges" | "charge", PropType::Real, 1) => {
                let mut v = Vec::new();
                v.try_reserve_exact(n_atoms).map_err(|_| StrucioError::parse("extxyz", "charges", "allocation failed"))?;
                charges = Some(v);
            }
            ("tags" | "tag", PropType::Int, 1) => {
                let mut v = Vec::new();
                v.try_reserve_exact(n_atoms).map_err(|_| StrucioError::parse("extxyz", "tags", "allocation failed"))?;
                tags = Some(v);
            }
            ("masses" | "mass", PropType::Real, 1) => {
                let mut v = Vec::new();
                v.try_reserve_exact(n_atoms).map_err(|_| StrucioError::parse("extxyz", "masses", "allocation failed"))?;
                masses = Some(v);
            }
            ("move_mask", PropType::Bool, c @ (1 | 3)) => {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).map_err(|_| StrucioError::parse("extxyz", "move_mask", "allocation failed"))?;
                move_mask_cols = Some((c, v));
            }
            _ => {
                if p.kind == PropType::Str {
                    has_str_col = true;
                }
                let arr = match p.kind {
                    PropType::Real => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(cap).map_err(|_| StrucioError::parse("extxyz", &p.name, "allocation failed"))?;
                        ArrayData::F64 { cols: p.cols, data: v }
                    }
                    PropType::Int => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(cap).map_err(|_| StrucioError::parse("extxyz", &p.name, "allocation failed"))?;
                        ArrayData::I64 { cols: p.cols, data: v }
                    }
                    PropType::Bool => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(cap).map_err(|_| StrucioError::parse("extxyz", &p.name, "allocation failed"))?;
                        ArrayData::Bool { cols: p.cols, data: v }
                    }
                    PropType::Str => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(cap).map_err(|_| StrucioError::parse("extxyz", &p.name, "allocation failed"))?;
                        ArrayData::Str { cols: p.cols, data: v }
                    }
                };
                extra_arrays.push((idx, arr));
                extra_names.push(p.name.clone());
            }
        }
    }

    let mut positions = Vec::new();
    positions
        .try_reserve_exact(n3)
        .map_err(|_| StrucioError::parse("extxyz", "pos", "allocation failed"))?;
    let mut row_numbers: Vec<i32> = Vec::new();
    let mut row_species: Vec<i32> = Vec::new();
    if has_numbers_col {
        row_numbers
            .try_reserve_exact(n_atoms)
            .map_err(|_| StrucioError::parse("extxyz", "Z", "allocation failed"))?;
    }
    if has_species_col {
        row_species
            .try_reserve_exact(n_atoms)
            .map_err(|_| StrucioError::parse("extxyz", "species", "allocation failed"))?;
    }

    let mut owned_toks: Vec<Vec<u8>> = Vec::new();
    for atom_idx in 0..n_atoms {
        let line = next_line(data, &mut pos).ok_or_else(|| {
            StrucioError::parse(
                "extxyz",
                format!("atom {atom_idx}"),
                format!("unexpected EOF: expected {n_atoms} atoms"),
            )
        })?;
        let use_quoted = has_str_col && (line.contains(&b'"') || line.contains(&b'\''));
        let mut fast_iter = split_ascii_ws(line);
        let mut owned_idx = 0usize;
        if use_quoted {
            owned_toks = split_atom_tokens(line)?;
        }
        let mut next_tok = || -> Option<&[u8]> {
            if use_quoted {
                let t = owned_toks.get(owned_idx).map(|v| v.as_slice());
                owned_idx += 1;
                t
            } else {
                fast_iter.next()
            }
        };

        let mut extra_cursor = 0usize;
        for (p_idx, p) in prop_specs.iter().enumerate() {
            match (p.name.as_str(), p.kind, p.cols) {
                ("species", PropType::Str, 1) => {
                    let tok = next_tok().ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing species")
                    })?;
                    let z = if let Some(z) = number_for_bytes(tok) {
                        z
                    } else if let Some(raw) = parse_i64_bytes(tok) {
                        validate_atomic_number(raw, &format!("atom {atom_idx} species"))?
                    } else {
                        return Err(StrucioError::parse(
                            "extxyz",
                            format!("atom {atom_idx}"),
                            format!("unknown element '{}'", String::from_utf8_lossy(tok)),
                        ));
                    };
                    row_species.push(z);
                }
                ("Z", PropType::Int, 1) => {
                    let tok = next_tok().ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing Z")
                    })?;
                    let raw = parse_i64_bytes(tok).ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid Z")
                    })?;
                    row_numbers.push(validate_atomic_number(raw, &format!("atom {atom_idx} Z"))?);
                }
                ("pos", PropType::Real, 3) => {
                    for k in 0..3 {
                        let tok = next_tok().ok_or_else(|| {
                            StrucioError::parse(
                                "extxyz",
                                format!("atom {atom_idx}"),
                                format!("missing pos[{k}]"),
                            )
                        })?;
                        let v = parse_f64_bytes(tok).ok_or_else(|| {
                            StrucioError::parse(
                                "extxyz",
                                format!("atom {atom_idx}"),
                                format!("invalid float '{}'", String::from_utf8_lossy(tok)),
                            )
                        })?;
                        positions.push(v);
                    }
                }
                _ if Some(p_idx) == forces_prop_idx => {
                    let out = forces.as_mut().unwrap();
                    for _ in 0..3 {
                        let tok = next_tok().ok_or_else(|| {
                            StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing force")
                        })?;
                        out.push(parse_f64_bytes(tok).ok_or_else(|| {
                            StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid force")
                        })?);
                    }
                }
                ("velo" | "velocities", PropType::Real, 3) => {
                    let out = velocities.as_mut().unwrap();
                    for _ in 0..3 {
                        let tok = next_tok().ok_or_else(|| {
                            StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing velocity")
                        })?;
                        out.push(parse_f64_bytes(tok).ok_or_else(|| {
                            StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid velocity")
                        })?);
                    }
                }
                ("momenta", PropType::Real, 3) => {
                    let out = momenta.as_mut().unwrap();
                    for _ in 0..3 {
                        let tok = next_tok().ok_or_else(|| {
                            StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing momentum")
                        })?;
                        out.push(parse_f64_bytes(tok).ok_or_else(|| {
                            StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid momentum")
                        })?);
                    }
                }
                ("initial_magmoms" | "magmoms" | "magmom", PropType::Real, 1) => {
                    let tok = next_tok().ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing magmom")
                    })?;
                    magmoms.as_mut().unwrap().push(parse_f64_bytes(tok).ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid magmom")
                    })?);
                }
                ("initial_charges" | "charges" | "charge", PropType::Real, 1) => {
                    let tok = next_tok().ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing charge")
                    })?;
                    charges.as_mut().unwrap().push(parse_f64_bytes(tok).ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid charge")
                    })?);
                }
                ("tags" | "tag", PropType::Int, 1) => {
                    let tok = next_tok().ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing tag")
                    })?;
                    let raw = parse_i64_bytes(tok).ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid tag")
                    })?;
                    let ti = i32::try_from(raw).map_err(|_| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "tag overflows i32")
                    })?;
                    tags.as_mut().unwrap().push(ti);
                }
                ("masses" | "mass", PropType::Real, 1) => {
                    let tok = next_tok().ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing mass")
                    })?;
                    masses.as_mut().unwrap().push(parse_f64_bytes(tok).ok_or_else(|| {
                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid mass")
                    })?);
                }
                ("move_mask", PropType::Bool, c @ (1 | 3)) => {
                    let (_, out) = move_mask_cols.as_mut().unwrap();
                    for _ in 0..c {
                        let tok = next_tok().ok_or_else(|| {
                            StrucioError::parse("extxyz", format!("atom {atom_idx}"), "missing move_mask")
                        })?;
                        let b = parse_bool_bytes(tok)
                            .or_else(|| match tok {
                                b"1" => Some(true),
                                b"0" => Some(false),
                                _ => None,
                            })
                            .ok_or_else(|| {
                                StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid move_mask")
                            })?;
                        out.push(b);
                    }
                }
                _ => {
                    debug_assert_eq!(extra_arrays[extra_cursor].0, p_idx);
                    let arr = &mut extra_arrays[extra_cursor].1;
                    extra_cursor += 1;
                    for _ in 0..p.cols {
                        let tok = next_tok().ok_or_else(|| {
                            StrucioError::parse(
                                "extxyz",
                                format!("atom {atom_idx}"),
                                format!("missing column '{}' (expected {total_cols} cols)", p.name),
                            )
                        })?;
                        match arr {
                            ArrayData::F64 { data, .. } => {
                                data.push(parse_f64_bytes(tok).ok_or_else(|| {
                                    StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid float")
                                })?);
                            }
                            ArrayData::I64 { data, .. } => {
                                data.push(parse_i64_bytes(tok).ok_or_else(|| {
                                    StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid int")
                                })?);
                            }
                            ArrayData::Bool { data, .. } => {
                                let b = parse_bool_bytes(tok)
                                    .or_else(|| match tok {
                                        b"1" => Some(true),
                                        b"0" => Some(false),
                                        _ => None,
                                    })
                                    .ok_or_else(|| {
                                        StrucioError::parse("extxyz", format!("atom {atom_idx}"), "invalid bool")
                                    })?;
                                data.push(u8::from(b));
                            }
                            ArrayData::Str { data, .. } => {
                                let s = std::str::from_utf8(tok).map_err(|_| {
                                    StrucioError::parse(
                                        "extxyz",
                                        format!("atom {atom_idx} '{}'", p.name),
                                        "string property contains invalid UTF-8",
                                    )
                                })?;
                                data.push(s.to_string());
                            }
                            ArrayData::I32 { .. } | ArrayData::F32 { .. } => unreachable!(),
                        }
                    }
                }
            }
        }
        if has_explicit_props && next_tok().is_some() {
            return Err(StrucioError::parse(
                "extxyz",
                format!("atom {atom_idx}"),
                format!("unexpected trailing columns (expected {total_cols})"),
            ));
        }
    }

    let numbers = if has_numbers_col && has_species_col {
        if row_numbers != row_species {
            return Err(StrucioError::parse(
                "extxyz",
                "species/Z",
                "conflicting 'species' and 'Z' columns in frame",
            ));
        }
        row_numbers
    } else if has_numbers_col {
        row_numbers
    } else if has_species_col {
        row_species
    } else {
        return Err(StrucioError::parse(
            "extxyz",
            "Properties",
            "frame has neither 'species' nor 'Z' column",
        ));
    };

    let mut constraints = Vec::new();
    if let Some((cols, mask)) = move_mask_cols {
        if cols == 1 {
            let mut fixed = Vec::new();
            for (i, &movable) in mask.iter().enumerate() {
                if !movable {
                    let idx = u32::try_from(i).map_err(|_| {
                        StrucioError::parse("extxyz", format!("atom {i}"), "atom index exceeds u32")
                    })?;
                    fixed.push(idx);
                }
            }
            if !fixed.is_empty() {
                constraints.push(Constraint::FixAtoms { indices: fixed });
            }
        } else {
            let mut fixed_all = Vec::new();
            for i in 0..n_atoms {
                let m = [!mask[i * 3], !mask[i * 3 + 1], !mask[i * 3 + 2]];
                if m == [true, true, true] {
                    let idx = u32::try_from(i).map_err(|_| {
                        StrucioError::parse("extxyz", format!("atom {i}"), "atom index exceeds u32")
                    })?;
                    fixed_all.push(idx);
                } else if m[0] || m[1] || m[2] {
                    let idx = u32::try_from(i).map_err(|_| {
                        StrucioError::parse("extxyz", format!("atom {i}"), "atom index exceeds u32")
                    })?;
                    constraints.push(Constraint::FixCartesian {
                        index: idx,
                        mask: m,
                    });
                }
            }
            if !fixed_all.is_empty() {
                constraints.push(Constraint::FixAtoms { indices: fixed_all });
            }
        }
    }

    let mut arrays = BTreeMap::new();
    for (name, (_, arr)) in extra_names.into_iter().zip(extra_arrays.into_iter()) {
        arrays.insert(name, arr);
    }

    let frame = Frame {
        numbers,
        positions,
        cell,
        pbc: final_pbc,
        energy,
        free_energy,
        forces,
        stress,
        velocities,
        momenta,
        magmoms,
        charges,
        tags,
        masses,
        constraints,
        info,
        arrays,
    };
    frame.validate()?;
    Ok(frame)
}

fn validate_info_key(key: &str) -> Result<()> {
    if key.is_empty()
        || key
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b == b'=' || b == b'"' || b == b'\'' || b == b'\\')
    {
        return Err(StrucioError::InvalidData(format!(
            "invalid extxyz metadata key '{key}'"
        )));
    }
    if key.eq_ignore_ascii_case("lattice")
        || key.eq_ignore_ascii_case("properties")
        || key.eq_ignore_ascii_case("pbc")
        || key.eq_ignore_ascii_case("energy")
        || key.eq_ignore_ascii_case("free_energy")
        || key.eq_ignore_ascii_case("stress")
    {
        return Err(StrucioError::InvalidData(format!(
            "metadata key '{key}' collides with reserved extxyz header key"
        )));
    }
    Ok(())
}

fn validate_array_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.bytes().any(|b| {
            b.is_ascii_whitespace()
                || b == b':'
                || b == b'"'
                || b == b'\''
                || b == b'='
                || b == b'\\'
        })
    {
        return Err(StrucioError::InvalidData(format!(
            "invalid extxyz array name '{name}'"
        )));
    }
    if matches!(
        name,
        "species"
            | "Z"
            | "pos"
            | "forces"
            | "force"
            | "velo"
            | "velocities"
            | "momenta"
            | "initial_magmoms"
            | "magmoms"
            | "magmom"
            | "initial_charges"
            | "charges"
            | "charge"
            | "tags"
            | "tag"
            | "masses"
            | "mass"
            | "move_mask"
    ) {
        return Err(StrucioError::InvalidData(format!(
            "array name '{name}' collides with reserved extxyz property name"
        )));
    }
    Ok(())
}

fn looks_like_typed_scalar(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.parse::<i64>().is_ok()
        || parse_f64_bytes(trimmed.as_bytes()).is_some()
        || parse_bool_bytes(trimmed.as_bytes()).is_some()
}

fn write_quoted_str(s: &str, out: &mut Vec<u8>) -> Result<()> {
    if s.contains(['\n', '\r']) {
        return Err(StrucioError::InvalidData(
            "extxyz field value cannot contain literal newline characters".to_string(),
        ));
    }
    if s.is_empty()
        || looks_like_typed_scalar(s)
        || s.bytes()
            .any(|b| b.is_ascii_whitespace() || b == b'"' || b == b'\'' || b == b'=' || b == b'\\')
    {
        out.push(b'"');
        for b in s.bytes() {
            if b == b'"' || b == b'\\' {
                out.push(b'\\');
            }
            out.push(b);
        }
        out.push(b'"');
    } else {
        out.extend_from_slice(s.as_bytes());
    }
    Ok(())
}

/// Format a single `Frame` as extxyz into `out` (reusing the buffer for zero-alloc streaming).
/// Emits 9-component symmetric stress tensors for maximum ASE compatibility.
pub fn format_frame_into(frame: &Frame, out: &mut Vec<u8>) -> Result<()> {
    frame.validate()?;
    for k in frame.info.keys() {
        validate_info_key(k)?;
    }
    for name in frame.arrays.keys() {
        validate_array_name(name)?;
    }
    let sd_mask = frame.cartesian_fix_mask()?;
    let n = frame.n_atoms();
    let mut ibuf = itoa::Buffer::new();
    let mut fbuf = ryu::Buffer::new();

    out.extend_from_slice(ibuf.format(n).as_bytes());
    out.push(b'\n');

    let mut wrote_kv = false;
    let mut sep = |buf: &mut Vec<u8>| {
        if wrote_kv {
            buf.push(b' ');
        }
        wrote_kv = true;
    };

    if let Some(cell) = frame.cell {
        sep(out);
        out.extend_from_slice(b"Lattice=\"");
        for (i, &v) in cell.iter().enumerate() {
            if i > 0 {
                out.push(b' ');
            }
            out.extend_from_slice(fbuf.format(v).as_bytes());
        }
        out.push(b'"');
    }

    let has_forces = frame.forces.is_some();
    let has_vel = frame.velocities.is_some();
    let has_mom = frame.momenta.is_some();
    let has_mag = frame.magmoms.is_some();
    let has_chg = frame.charges.is_some();
    let has_tags = frame.tags.is_some();
    let has_masses = frame.masses.is_some();
    let move_mask_cols = sd_mask.as_ref().map(|m| {
        if m.iter()
            .all(|&row| row == [true, true, true] || row == [false, false, false])
        {
            1usize
        } else {
            3usize
        }
    });

    sep(out);
    out.extend_from_slice(b"Properties=species:S:1:pos:R:3");
    if has_forces {
        out.extend_from_slice(b":forces:R:3");
    }
    if has_vel {
        out.extend_from_slice(b":velo:R:3");
    }
    if has_mom {
        out.extend_from_slice(b":momenta:R:3");
    }
    if has_mag {
        out.extend_from_slice(b":initial_magmoms:R:1");
    }
    if has_chg {
        out.extend_from_slice(b":initial_charges:R:1");
    }
    if has_tags {
        out.extend_from_slice(b":tags:I:1");
    }
    if has_masses {
        out.extend_from_slice(b":masses:R:1");
    }
    if let Some(cols) = move_mask_cols {
        out.extend_from_slice(b":move_mask:L:");
        out.extend_from_slice(ibuf.format(cols).as_bytes());
    }
    for (name, arr) in &frame.arrays {
        let code = match arr {
            ArrayData::F32 { .. } | ArrayData::F64 { .. } => 'R',
            ArrayData::I32 { .. } | ArrayData::I64 { .. } => 'I',
            ArrayData::Bool { .. } => 'L',
            ArrayData::Str { .. } => 'S',
        };
        out.push(b':');
        out.extend_from_slice(name.as_bytes());
        out.push(b':');
        out.push(code as u8);
        out.push(b':');
        out.extend_from_slice(ibuf.format(arr.cols()).as_bytes());
    }

    if let Some(e) = frame.energy {
        sep(out);
        out.extend_from_slice(b"energy=");
        out.extend_from_slice(fbuf.format(e).as_bytes());
    }
    if let Some(fe) = frame.free_energy {
        sep(out);
        out.extend_from_slice(b"free_energy=");
        out.extend_from_slice(fbuf.format(fe).as_bytes());
    }
    if let Some(st) = frame.stress {
        // Emit symmetric 3x3 row-major matrix `[xx, xy, xz, xy, yy, yz, xz, yz, zz]` for ASE compatibility.
        let mat = [st[0], st[5], st[4], st[5], st[1], st[3], st[4], st[3], st[2]];
        sep(out);
        out.extend_from_slice(b"stress=\"");
        for (i, &v) in mat.iter().enumerate() {
            if i > 0 {
                out.push(b' ');
            }
            out.extend_from_slice(fbuf.format(v).as_bytes());
        }
        out.push(b'"');
    }

    for (k, v) in &frame.info {
        sep(out);
        out.extend_from_slice(k.as_bytes());
        out.push(b'=');
        write_meta_value(v, out, &mut ibuf, &mut fbuf)?;
    }

    sep(out);
    out.extend_from_slice(b"pbc=\"");
    for (i, &flag) in frame.pbc.iter().enumerate() {
        if i > 0 {
            out.push(b' ');
        }
        out.push(if flag { b'T' } else { b'F' });
    }
    out.push(b'"');
    out.push(b'\n');

    for i in 0..n {
        out.extend_from_slice(symbol_for_number(frame.numbers[i]).as_bytes());
        for k in 0..3 {
            out.push(b' ');
            out.extend_from_slice(fbuf.format(frame.positions[i * 3 + k]).as_bytes());
        }
        if let Some(ref f) = frame.forces {
            for k in 0..3 {
                out.push(b' ');
                out.extend_from_slice(fbuf.format(f[i * 3 + k]).as_bytes());
            }
        }
        if let Some(ref v) = frame.velocities {
            for k in 0..3 {
                out.push(b' ');
                out.extend_from_slice(fbuf.format(v[i * 3 + k]).as_bytes());
            }
        }
        if let Some(ref m) = frame.momenta {
            for k in 0..3 {
                out.push(b' ');
                out.extend_from_slice(fbuf.format(m[i * 3 + k]).as_bytes());
            }
        }
        if let Some(ref mg) = frame.magmoms {
            out.push(b' ');
            out.extend_from_slice(fbuf.format(mg[i]).as_bytes());
        }
        if let Some(ref q) = frame.charges {
            out.push(b' ');
            out.extend_from_slice(fbuf.format(q[i]).as_bytes());
        }
        if let Some(ref t) = frame.tags {
            out.push(b' ');
            out.extend_from_slice(ibuf.format(t[i]).as_bytes());
        }
        if let Some(ref ms) = frame.masses {
            out.push(b' ');
            out.extend_from_slice(fbuf.format(ms[i]).as_bytes());
        }
        if let Some(ref m) = sd_mask {
            let cols = move_mask_cols.unwrap();
            if cols == 1 {
                out.push(b' ');
                out.push(if m[i][0] { b'T' } else { b'F' });
            } else {
                for k in 0..3 {
                    out.push(b' ');
                    out.push(if m[i][k] { b'T' } else { b'F' });
                }
            }
        }
        for arr in frame.arrays.values() {
            let cols = arr.cols();
            let base = i * cols;
            match arr {
                ArrayData::F64 { data, .. } => {
                    for &v in &data[base..base + cols] {
                        out.push(b' ');
                        out.extend_from_slice(fbuf.format(v).as_bytes());
                    }
                }
                ArrayData::F32 { data, .. } => {
                    for &v in &data[base..base + cols] {
                        out.push(b' ');
                        out.extend_from_slice(fbuf.format(v).as_bytes());
                    }
                }
                ArrayData::I64 { data, .. } => {
                    for &v in &data[base..base + cols] {
                        out.push(b' ');
                        out.extend_from_slice(ibuf.format(v).as_bytes());
                    }
                }
                ArrayData::I32 { data, .. } => {
                    for &v in &data[base..base + cols] {
                        out.push(b' ');
                        out.extend_from_slice(ibuf.format(v).as_bytes());
                    }
                }
                ArrayData::Bool { data, .. } => {
                    for &v in &data[base..base + cols] {
                        out.push(b' ');
                        out.push(if v != 0 { b'T' } else { b'F' });
                    }
                }
                ArrayData::Str { data, .. } => {
                    for s in &data[base..base + cols] {
                        out.push(b' ');
                        write_quoted_str(s, out)?;
                    }
                }
            }
        }
        out.push(b'\n');
    }

    Ok(())
}

fn write_meta_value(
    v: &MetaValue,
    out: &mut Vec<u8>,
    ibuf: &mut itoa::Buffer,
    fbuf: &mut ryu::Buffer,
) -> Result<()> {
    match v {
        MetaValue::Null => out.extend_from_slice(b"null"),
        MetaValue::Bool(b) => out.push(if *b { b'T' } else { b'F' }),
        MetaValue::Int(i) => out.extend_from_slice(ibuf.format(*i).as_bytes()),
        MetaValue::Float(f) => out.extend_from_slice(fbuf.format(*f).as_bytes()),
        MetaValue::String(s) => write_quoted_str(s, out)?,
        MetaValue::IntVec(vs) => {
            out.push(b'"');
            for (i, &x) in vs.iter().enumerate() {
                if i > 0 {
                    out.push(b' ');
                }
                out.extend_from_slice(ibuf.format(x).as_bytes());
            }
            out.push(b'"');
        }
        MetaValue::FloatVec(vs) => {
            out.push(b'"');
            for (i, &x) in vs.iter().enumerate() {
                if i > 0 {
                    out.push(b' ');
                }
                out.extend_from_slice(fbuf.format(x).as_bytes());
            }
            out.push(b'"');
        }
        MetaValue::Matrix { rows, cols, data } => {
            if rows.checked_mul(*cols) != Some(data.len()) {
                return Err(StrucioError::InvalidData(format!(
                    "matrix metadata shape {rows}x{cols} does not match data length {}",
                    data.len()
                )));
            }
            if data.iter().any(|v| !v.is_finite()) {
                return Err(StrucioError::InvalidData(
                    "matrix metadata contains non-finite value".to_string(),
                ));
            }
            out.push(b'"');
            out.push(b'[');
            for r in 0..*rows {
                if r > 0 {
                    out.push(b',');
                }
                out.push(b'[');
                for c in 0..*cols {
                    if c > 0 {
                        out.push(b',');
                    }
                    out.extend_from_slice(fbuf.format(data[r * cols + c]).as_bytes());
                }
                out.push(b']');
            }
            out.push(b']');
            out.push(b'"');
        }
        MetaValue::Json(j) => write_quoted_str(&j.to_string(), out)?,
    }
    Ok(())
}

/// Indexed O(1) random-access handle for multi-frame `XYZ` / `extxyz` files.
#[derive(Debug)]
pub struct ExtXyzReader {
    path: PathBuf,
    file: File,
    offsets: Vec<u64>,
    lengths: Vec<u64>,
    atom_counts: Vec<usize>,
    detected_format: FormatKind,
    report: ScanReport,
}

impl ExtXyzReader {
    /// Scan frame offsets across an XYZ / extxyz file using buffered byte scanning.
    /// Tolerates incomplete trailing frames (sets `report.file_incomplete = true`).
    /// If the final frame ends without a trailing newline, it is validated before entering the index.
    pub fn open(path: impl AsRef<Path>, cancel: Option<&CancelToken>) -> Result<Self> {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut reader = BufReader::with_capacity(
            256 * 1024,
            file.try_clone().map_err(|e| StrucioError::io(&path, e))?,
        );

        let mut offsets = Vec::new();
        let mut lengths = Vec::new();
        let mut atom_counts = Vec::new();
        let mut report = ScanReport {
            file_incomplete: false,
            scan_completed: true,
            warnings: Vec::new(),
        };
        let mut detected_format = FormatKind::Xyz;

        let mut line = Vec::with_capacity(256);
        let mut byte_pos: u64 = 0;
        let mut bytes_since_cancel: usize = 0;

        loop {
            if let Some(tok) = cancel
                && bytes_since_cancel >= 256 * 1024
            {
                tok.check()?;
                bytes_since_cancel = 0;
            }

            let frame_start;
            let n_atoms: usize;
            loop {
                line.clear();
                let n = reader
                    .read_until(b'\n', &mut line)
                    .map_err(|e| StrucioError::io(&path, e))?;
                if n == 0 {
                    frame_start = u64::MAX;
                    n_atoms = 0;
                    break;
                }
                bytes_since_cancel += n;
                let trimmed = trim_ascii(&line);
                if trimmed.is_empty() {
                    byte_pos += n as u64;
                    continue;
                }
                match parse_i64_bytes(trimmed)
                    .filter(|&v| v >= 0)
                    .and_then(|v| usize::try_from(v).ok())
                {
                    Some(v) => {
                        frame_start = byte_pos;
                        byte_pos += n as u64;
                        n_atoms = v;
                        break;
                    }
                    None => {
                        report.file_incomplete = true;
                        report.warnings.push(ParseWarning {
                            code: "INVALID_FRAME_HEADER",
                            message: format!(
                                "stopped scanning at byte {byte_pos}: invalid atom count"
                            ),
                        });
                        frame_start = u64::MAX;
                        n_atoms = 0;
                        break;
                    }
                }
            }

            if frame_start == u64::MAX {
                break;
            }

            line.clear();
            let cn = reader
                .read_until(b'\n', &mut line)
                .map_err(|e| StrucioError::io(&path, e))?;
            if cn == 0 {
                report.file_incomplete = true;
                report.warnings.push(ParseWarning {
                    code: "TRUNCATED_FRAME",
                    message: format!("frame {} missing comment line at EOF", offsets.len()),
                });
                break;
            }
            bytes_since_cancel += cn;
            byte_pos += cn as u64;

            let mut frame_is_extxyz = false;
            if detected_format == FormatKind::Xyz {
                if let Ok(comment_str) = std::str::from_utf8(&line)
                    && is_extxyz_comment(comment_str)
                {
                    frame_is_extxyz = true;
                }
            }

            let mut truncated = false;
            let mut last_row_unterminated = false;
            for _ in 0..n_atoms {
                if let Some(tok) = cancel
                    && bytes_since_cancel >= 256 * 1024
                {
                    tok.check()?;
                    bytes_since_cancel = 0;
                }
                line.clear();
                let an = reader
                    .read_until(b'\n', &mut line)
                    .map_err(|e| StrucioError::io(&path, e))?;
                if an == 0 {
                    truncated = true;
                    break;
                }
                bytes_since_cancel += an;
                byte_pos += an as u64;
                last_row_unterminated = !line.ends_with(b"\n");
            }
            if truncated {
                report.file_incomplete = true;
                report.warnings.push(ParseWarning {
                    code: "TRUNCATED_FRAME",
                    message: format!(
                        "frame {} truncated before reaching {n_atoms} atoms",
                        offsets.len()
                    ),
                });
                break;
            }

            let frame_len = byte_pos - frame_start;
            // Validate unterminated final row so partial writes never enter the index,
            // while distinguishing semantic validation errors from truncation.
            if last_row_unterminated {
                if let Some(tok) = cancel {
                    tok.check()?;
                }
                let frame_len_usize = usize::try_from(frame_len).map_err(|_| {
                    StrucioError::parse("extxyz", "tail", "final frame size overflows usize")
                })?;
                let mut probe = Vec::new();
                probe.try_reserve_exact(frame_len_usize).map_err(|_| {
                    StrucioError::parse("extxyz", "tail", "allocation failed for tail validation")
                })?;
                probe.resize(frame_len_usize, 0);
                read_at_exact(&file, frame_start, &mut probe)
                    .map_err(|e| StrucioError::io(&path, e))?;
                if let Err(err) = parse_frame_bytes(&probe) {
                    let msg = err.to_string();
                    let is_trunc = msg.contains("unexpected EOF")
                        || msg.contains("missing ")
                        || msg.contains("unterminated quote")
                        || msg.contains("exceeds remaining frame bytes");
                    if is_trunc {
                        report.file_incomplete = true;
                        report.warnings.push(ParseWarning {
                            code: "TRUNCATED_FRAME",
                            message: format!(
                                "frame {} has incomplete final row without newline: {msg}",
                                offsets.len()
                            ),
                        });
                    } else {
                        report.warnings.push(ParseWarning {
                            code: "INVALID_FINAL_FRAME",
                            message: format!(
                                "frame {} rejected due to validation error: {msg}",
                                offsets.len()
                            ),
                        });
                    }
                    break;
                }
            }

            if frame_is_extxyz {
                detected_format = FormatKind::ExtXyz;
            }
            offsets.push(frame_start);
            lengths.push(frame_len);
            atom_counts.push(n_atoms);
        }

        Ok(Self {
            path,
            file,
            offsets,
            lengths,
            atom_counts,
            detected_format,
            report,
        })
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    pub fn format(&self) -> FormatKind {
        self.detected_format
    }

    pub fn report(&self) -> &ScanReport {
        &self.report
    }

    pub fn atom_counts(&self) -> &[usize] {
        &self.atom_counts
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// O(1) random-access read of frame `index` (supports negative indexing).
    pub fn read_frame(&self, index: i64) -> Result<Frame> {
        let len_i = self.offsets.len() as i64;
        let idx = if index < 0 { len_i + index } else { index };
        if idx < 0 || idx >= len_i {
            return Err(StrucioError::IndexOutOfBounds {
                index,
                len: self.offsets.len(),
            });
        }
        let i = idx as usize;
        let offset = self.offsets[i];
        let length = usize::try_from(self.lengths[i]).map_err(|_| {
            StrucioError::parse("extxyz", format!("frame {i}"), "frame size overflows usize")
        })?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(length).map_err(|_| {
            StrucioError::parse("extxyz", format!("frame {i}"), "allocation failed for frame read")
        })?;
        buf.resize(length, 0);
        read_at_exact(&self.file, offset, &mut buf).map_err(|e| StrucioError::io(&self.path, e))?;
        parse_frame_bytes(&buf)
    }
}

/// Read all frames from an arbitrary reader (e.g. decompressed `.gz` / `.zst` stream).
pub fn read_all_from_reader<R: Read>(reader: R, cancel: Option<&CancelToken>) -> Result<Vec<Frame>> {
    let mut br = BufReader::with_capacity(256 * 1024, reader);
    let mut frames = Vec::new();
    let mut chunk = Vec::with_capacity(4096);
    let mut line = Vec::with_capacity(256);

    let mut bytes_since_cancel: usize = 0;

    loop {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        chunk.clear();
        let n_atoms: usize = loop {
            line.clear();
            let n = br.read_until(b'\n', &mut line).map_err(StrucioError::io_plain)?;
            if n == 0 {
                return Ok(frames);
            }
            bytes_since_cancel += n;
            if let Some(tok) = cancel
                && bytes_since_cancel >= 256 * 1024
            {
                tok.check()?;
                bytes_since_cancel = 0;
            }
            if trim_ascii(&line).is_empty() {
                continue;
            }
            let v = parse_i64_bytes(trim_ascii(&line))
                .filter(|&v| v >= 0)
                .ok_or_else(|| {
                    StrucioError::parse("extxyz", format!("frame {}", frames.len()), "invalid atom count")
                })?;
            let cnt = usize::try_from(v).map_err(|_| {
                StrucioError::parse("extxyz", format!("frame {}", frames.len()), "atom count overflows usize")
            })?;
            chunk.extend_from_slice(&line);
            break cnt;
        };

        line.clear();
        let cn = br.read_until(b'\n', &mut line).map_err(StrucioError::io_plain)?;
        if cn == 0 {
            return Err(StrucioError::parse(
                "extxyz",
                format!("frame {}", frames.len()),
                "truncated comment line",
            ));
        }
        bytes_since_cancel += cn;
        chunk.extend_from_slice(&line);

        for _ in 0..n_atoms {
            if let Some(tok) = cancel
                && bytes_since_cancel >= 256 * 1024
            {
                tok.check()?;
                bytes_since_cancel = 0;
            }
            line.clear();
            let an = br.read_until(b'\n', &mut line).map_err(StrucioError::io_plain)?;
            if an == 0 {
                return Err(StrucioError::parse(
                    "extxyz",
                    format!("frame {}", frames.len()),
                    "truncated atom block",
                ));
            }
            bytes_since_cancel += an;
            chunk.extend_from_slice(&line);
        }

        frames.push(parse_frame_bytes(&chunk)?);
    }
}

/// Write a frame directly to a `Write` sink.
pub fn write_frame<W: Write>(frame: &Frame, writer: &mut W) -> Result<()> {
    let est_cap = frame
        .n_atoms()
        .checked_mul(64)
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| StrucioError::InvalidData("extxyz buffer size overflow".to_string()))?;
    let mut buf = Vec::new();
    buf.try_reserve(est_cap)
        .map_err(|_| StrucioError::InvalidData("extxyz buffer allocation failed".to_string()))?;
    format_frame_into(frame, &mut buf)?;
    writer.write_all(&buf).map_err(StrucioError::io_plain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_roundtrip_extxyz() {
        let sample = "\
3
Lattice=\"10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0\" Properties=species:S:1:pos:R:3:forces:R:3:move_mask:L:1 energy=-14.2345 free_energy=-14.24 stress=\"0.1 0.2 0.3 0.01 0.02 0.03\" config_type=\"md run\" step=0 pbc=\"T T F\"
O 1.0 2.0 3.0 0.1 -0.2 0.3 F
H 1.96 2.0 3.0 0.0 0.5D-01 -0.1 T
H 0.76 2.92 3.0 -0.1 0.15 -0.2 T
";
        let frame = parse_frame_bytes(sample.as_bytes()).unwrap();
        assert_eq!(frame.n_atoms(), 3);
        assert_eq!(frame.numbers, vec![8, 1, 1]);
        assert_eq!(frame.pbc, [true, true, false]);
        assert_eq!(frame.fixed_indices(), vec![0]);
        assert!((frame.energy.unwrap() - (-14.2345)).abs() < 1e-12);
        assert!((frame.free_energy.unwrap() - (-14.24)).abs() < 1e-12);
        assert!((frame.forces.as_ref().unwrap()[4] - 0.05).abs() < 1e-12);
        assert_eq!(
            frame.info.get("config_type"),
            Some(&MetaValue::String("md run".to_string()))
        );
        // Integer `0` must stay Int, not Bool.
        assert_eq!(frame.info.get("step"), Some(&MetaValue::Int(0)));

        let mut buf = Vec::new();
        format_frame_into(&frame, &mut buf).unwrap();
        // Writer must emit 9-component stress matrix for ASE compatibility.
        let text = String::from_utf8(buf.clone()).unwrap();
        assert!(text.contains("stress=\"0.1 0.03 0.02 0.03 0.2 0.01 0.02 0.01 0.3\""));

        let back = parse_frame_bytes(&buf).unwrap();
        assert_eq!(back.numbers, frame.numbers);
        assert_eq!(back.pbc, frame.pbc);
        assert_eq!(back.fixed_indices(), vec![0]);
        assert!((back.energy.unwrap() - frame.energy.unwrap()).abs() < 1e-12);
        assert_eq!(back.stress, frame.stress);
        for (a, b) in back.positions.iter().zip(frame.positions.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn standalone_comment_token_preserves_following_kv() {
        let sample = "1\nsample Properties=species:S:1:pos:R:3:forces:R:3 energy=-1.5\nH 0 0 0 1 2 3\n";
        let frame = parse_frame_bytes(sample.as_bytes()).unwrap();
        assert_eq!(frame.forces.unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(frame.energy, Some(-1.5));
    }

    #[test]
    fn incomplete_tail_and_mid_row_truncation_excluded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("partial_row.extxyz");
        std::fs::write(
            &path,
            "2\nLattice=\"5 0 0 0 5 0 0 0 5\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"\nH 0 0 0\nH 1 0 0\n1\ncomment\nH 0.1 0.",
        )
        .unwrap();
        let reader = ExtXyzReader::open(&path, None).unwrap();
        assert_eq!(reader.len(), 1);
        assert!(reader.report().file_incomplete);
        assert_eq!(reader.read_frame(-1).unwrap().n_atoms(), 2);

        // Complete final frame without trailing newline is preserved.
        let path_ok = dir.path().join("no_trailing_nl.extxyz");
        std::fs::write(
            &path_ok,
            "1\nProperties=species:S:1:pos:R:3\nH 0.1 0.2 0.3",
        )
        .unwrap();
        let reader_ok = ExtXyzReader::open(&path_ok, None).unwrap();
        assert_eq!(reader_ok.len(), 1);
        assert!(!reader_ok.report().file_incomplete);
        assert_eq!(reader_ok.read_frame(-1).unwrap().positions, vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn pre_cancelled_scan_returns_cancelled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.xyz");
        std::fs::write(&path, "1\nhi\nH 0 0 0\n").unwrap();
        let tok = CancelToken::new();
        tok.cancel();
        assert!(matches!(
            ExtXyzReader::open(&path, Some(&tok)),
            Err(StrucioError::Cancelled)
        ));
    }

    #[test]
    fn reject_invalid_metadata_utf8_and_asymmetric_stress() {
        assert!(parse_frame_bytes(b"1\n\xff\xfe\nH 0 0 0\n").is_err());
        assert!(parse_frame_bytes(b"1\nLattice=\"1 2 3\"\nH 0 0 0\n").is_err());
        assert!(parse_frame_bytes(b"1\npbc=\"T T\"\nH 0 0 0\n").is_err());
        assert!(parse_frame_bytes(b"1\nstress=\"1 2 0 9 1 0 0 0 1\"\nH 0 0 0\n").is_err());
        assert!(parse_frame_bytes(b"1\nProperties=species:S:1:Z:I:1:pos:R:3\nH 8 0 0 0\n").is_err());
        assert!(parse_frame_bytes(b"999999999\nhi\nH 0 0 0\n").is_err());
        // H1: invalid UTF-8 inside string property array
        assert!(
            parse_frame_bytes(b"1\nProperties=species:S:1:pos:R:3:label:S:1\nH 0 0 0 \xff\n").is_err()
        );
        // M3: unterminated quoted header value
        assert!(parse_frame_bytes(b"1\nProperties=species:S:1:pos:R:3 label=\"unfinished\nH 0 0 0\n").is_err());
    }

    #[test]
    fn case_insensitive_header_and_trailing_col_and_quoted_numeric_meta() {
        // H2: uppercase PROPERTIES parsed identically, not silently dropped
        let upper = "1\nPROPERTIES=species:S:1:tags:I:1:pos:R:3\nH 7 1 2 3\n";
        let f = parse_frame_bytes(upper.as_bytes()).unwrap();
        assert_eq!(f.tags, Some(vec![7]));
        assert_eq!(f.positions, vec![1.0, 2.0, 3.0]);

        // H2: unexpected trailing column rejected when explicit Properties present
        let extra = "1\nProperties=species:S:1:pos:R:3\nH 1 2 3 99\n";
        assert!(parse_frame_bytes(extra.as_bytes()).is_err());

        // L5: quoted numeric string stays String through roundtrip
        let quoted = "1\nProperties=species:S:1:pos:R:3 code=\"001\"\nH 0 0 0\n";
        let qf = parse_frame_bytes(quoted.as_bytes()).unwrap();
        assert_eq!(qf.info.get("code"), Some(&MetaValue::String("001".to_string())));
        let mut out = Vec::new();
        format_frame_into(&qf, &mut out).unwrap();
        let qf2 = parse_frame_bytes(&out).unwrap();
        assert_eq!(qf2.info.get("code"), Some(&MetaValue::String("001".to_string())));
    }

    #[test]
    fn writer_rejects_bad_keys_and_array_names() {
        let mut f = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        f.info.insert("Properties".to_string(), MetaValue::String("bad".to_string()));
        let mut out = Vec::new();
        assert!(format_frame_into(&f, &mut out).is_err());

        let mut f2 = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        f2.info.insert("bad\nkey".to_string(), MetaValue::Int(1));
        assert!(format_frame_into(&f2, &mut out).is_err());

        let mut f3 = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        f3.arrays.insert(
            "bad:name".to_string(),
            ArrayData::I64 { cols: 1, data: vec![1] },
        );
        assert!(format_frame_into(&f3, &mut out).is_err());
    }

    #[test]
    fn semantic_error_in_unterminated_final_frame_preserves_diagnostic_and_format() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("semantic_tail.xyz");
        std::fs::write(
            &path,
            "1\nplain\nH 0 0 0\n1\nProperties=species:S:1:pos:R:3 stress=\"1 2 0 9 1 0 0 0 1\"\nH 0 0 0",
        )
        .unwrap();
        let reader = ExtXyzReader::open(&path, None).unwrap();
        assert_eq!(reader.len(), 1);
        assert_eq!(reader.format(), FormatKind::Xyz); // L4: format not polluted by rejected tail
        assert_eq!(reader.report().warnings[0].code, "INVALID_FINAL_FRAME"); // M4

        // Short unterminated final row ("H") must be classified as TRUNCATED_FRAME.
        let trunc_path = dir.path().join("short_tail.xyz");
        std::fs::write(&trunc_path, "1\nplain\nH 0 0 0\n1\ncomment\nH").unwrap();
        let trunc_reader = ExtXyzReader::open(&trunc_path, None).unwrap();
        assert_eq!(trunc_reader.len(), 1);
        assert!(trunc_reader.report().file_incomplete);
        assert_eq!(trunc_reader.report().warnings[0].code, "TRUNCATED_FRAME");

        // Missing value before next key=value must not consume subsequent key.
        assert!(
            parse_frame_bytes(b"1\nProperties=species:S:1:pos:R:3 label= energy=-1.5\nH 0 0 0\n")
                .is_err()
        );

        // Typed vector and matrix metadata must round-trip with shapes preserved.
        let mut vf = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        vf.info.insert("ivec".to_string(), MetaValue::IntVec(vec![1, 2]));
        vf.info.insert("fvec".to_string(), MetaValue::FloatVec(vec![1.5, 2.5]));
        vf.info.insert(
            "mat".to_string(),
            MetaValue::Matrix {
                rows: 2,
                cols: 2,
                data: vec![1.0, 2.0, 3.0, 4.0],
            },
        );
        let mut vout = Vec::new();
        format_frame_into(&vf, &mut vout).unwrap();
        let vf2 = parse_frame_bytes(&vout).unwrap();
        assert_eq!(vf2.info.get("ivec"), Some(&MetaValue::IntVec(vec![1, 2])));
        assert_eq!(
            vf2.info.get("fvec"),
            Some(&MetaValue::FloatVec(vec![1.5, 2.5]))
        );
        assert_eq!(
            vf2.info.get("mat"),
            Some(&MetaValue::Matrix {
                rows: 2,
                cols: 2,
                data: vec![1.0, 2.0, 3.0, 4.0],
            })
        );

        // Missing value before next key=value in unterminated tail must be INVALID_FINAL_FRAME, not TRUNCATED_FRAME.
        let bad_kv_path = dir.path().join("bad_kv_tail.xyz");
        std::fs::write(
            &bad_kv_path,
            "1\nplain\nH 0 0 0\n1\nProperties=species:S:1:pos:R:3 label= energy=-1.5\nH 0 0 0",
        )
        .unwrap();
        let bad_kv_reader = ExtXyzReader::open(&bad_kv_path, None).unwrap();
        assert_eq!(bad_kv_reader.len(), 1);
        assert!(!bad_kv_reader.report().file_incomplete);
        assert_eq!(bad_kv_reader.report().warnings[0].code, "INVALID_FINAL_FRAME");
    }

    #[test]
    fn ref_energy_and_ref_forces_fallback() {
        let raw = "\
2
Lattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy=-12.5 pbc=\"T T T\"
H 0.0 0.0 0.0 0.3 0.4 0.0
O 1.0 0.0 0.0 -0.1 0.0 0.0
";
        let frame = parse_frame_bytes(raw.as_bytes()).unwrap();
        assert_eq!(frame.energy, Some(-12.5));
        assert_eq!(frame.info.get("REF_energy"), Some(&MetaValue::Float(-12.5)));
        let f = frame.forces.as_ref().expect("REF_forces populated frame.forces");
        assert_eq!(f.len(), 6);
        assert!((frame.fmax(true).unwrap() - 0.5).abs() < 1e-12);

        // Primary energy/forces take precedence over REF_* aliases.
        let both = "\
1
Properties=species:S:1:pos:R:3:REF_forces:R:3:forces:R:3 REF_energy=-9.0 energy=-1.5 pbc=\"F F F\"
H 0.0 0.0 0.0 9.0 0.0 0.0 0.0 0.25 0.0
";
        let frame2 = parse_frame_bytes(both.as_bytes()).unwrap();
        assert_eq!(frame2.energy, Some(-1.5));
        assert!((frame2.fmax(true).unwrap() - 0.25).abs() < 1e-12);

        // free_energy beats REF_energy, and mixed-case Ref_Forces + quoted DFT_energy are supported.
        let free_beats_ref = "\
1
Properties=species:S:1:pos:R:3:Ref_Forces:R:3 REF_energy=-99.0 free_energy=-3.25 pbc=\"F F F\"
H 0.0 0.0 0.0 0.6 0.8 0.0
";
        let frame3 = parse_frame_bytes(free_beats_ref.as_bytes()).unwrap();
        assert_eq!(frame3.energy, None);
        assert_eq!(frame3.free_energy, Some(-3.25));
        assert_eq!(frame3.effective_energy(), Some(-3.25));
        assert!((frame3.fmax(true).unwrap() - 1.0).abs() < 1e-12);

        let quoted_dft = "\
1
Properties=species:S:1:pos:R:3 DFT_energy=\"-8.5\" pbc=\"F F F\"
H 0.0 0.0 0.0
";
        let frame4 = parse_frame_bytes(quoted_dft.as_bytes()).unwrap();
        assert_eq!(frame4.energy, Some(-8.5));
    }
}
