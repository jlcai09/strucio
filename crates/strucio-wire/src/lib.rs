//! Pure-bytes binary wire protocol codec (`CWB1` / `CWS1` + `qdelta16-split-v1`).
//!
//! Zero network, HTTP, or async-runtime dependencies so it can be embedded
//! directly in CLI tools, desktop apps, or Python bindings.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strucio_core::{FrameBatchF32, Result, StrucioError, symbol_for_number};

pub const CWB1_MAGIC: &[u8; 4] = b"CWB1";
pub const CWS1_MAGIC: &[u8; 4] = b"CWS1";
pub const CWS_RECORD_CHUNK: u8 = 1;
pub const CWS_RECORD_DONE: u8 = 2;
pub const CWS_RECORD_ERROR: u8 = 3;
pub const QDELTA16_SCALE: f64 = 1000.0;
pub const QDELTA16_ENCODING: &str = "qdelta16-split-v1";
pub const VARIABLE_ATOMS_ENCODING: &str = "variable-atoms-v1";

const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
const MAX_PAYLOAD_BYTES: usize = 1024 * 1024 * 1024;

/// Position encoding codec for `CWB1` payloads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PositionCodec {
    #[default]
    Raw,
    QDelta16,
}

impl PositionCodec {
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "raw" => Some(Self::Raw),
            "qdelta16" | "qdelta16-split-v1" => Some(Self::QDelta16),
            _ => None,
        }
    }
}

/// Metadata entry describing one contiguous array inside the `CWB1` binary section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArraySliceMeta {
    pub offset: usize,
    pub byte_length: usize,
    pub shape: Vec<usize>,
}

/// JSON header embedded at the front of every `CWB1` payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cwb1Header {
    pub version: u32,
    pub dtype: String,
    pub int_dtype: String,
    pub start: usize,
    pub count: usize,
    pub n_frames_total: usize,
    pub n_atoms: usize,
    pub topology_stable: bool,
    pub path: String,
    pub name: String,
    pub format: String,
    pub symbols: Vec<String>,
    pub numbers: Vec<i32>,
    pub pbc: [bool; 3],
    pub arrays: BTreeMap<String, ArraySliceMeta>,
    pub nan_means_null: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_encoding: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positions_encoding: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positions_scale: Option<f64>,
}

/// Caller-supplied metadata for `encode_cwb1`.
#[derive(Debug, Clone)]
pub struct Cwb1Meta<'a> {
    pub start: usize,
    pub n_frames_total: usize,
    pub path: &'a str,
    pub name: &'a str,
    pub format: &'a str,
    pub frame_indices: Option<&'a [i32]>,
}

/// Decoded `CWB1` structure batch (`tags` and `fixed_mask` are optional row-major `[count, n_atoms]`).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedCwb1 {
    pub header: Cwb1Header,
    pub positions: Vec<f32>,
    pub frame_indices: Option<Vec<i32>>,
    pub cells: Vec<f32>,
    pub tags: Option<Vec<i32>>,
    pub energy: Vec<f32>,
    pub fmax: Vec<f32>,
    pub fixed_mask: Option<Vec<u8>>,
}

/// Single record decoded from a `CWS1` stream.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamRecord {
    Chunk(Vec<u8>),
    Done(serde_json::Value),
    Error {
        code: String,
        message: String,
        raw: serde_json::Value,
    },
}

/// Encode `[count, n_atoms, 3]` row-major `f32` positions into `qdelta16-split-v1`.
///
/// Returns `None` (caller falls back to raw `f32`) when `count < 2`, `n_atoms == 0`,
/// any quantized coordinate is non-finite or overflows `i32`, or any frame-to-frame
/// quantized delta falls outside `[-32767, 32767]`.
pub fn encode_qdelta16(
    positions: &[f32],
    count: usize,
    n_atoms: usize,
) -> Option<(Vec<i32>, Vec<u8>)> {
    if count < 2 || n_atoms == 0 {
        return None;
    }
    let stride = n_atoms.checked_mul(3)?;
    let total = count.checked_mul(stride)?;
    if positions.len() != total {
        return None;
    }

    let quantize_frame = |slice: &[f32], out: &mut [i64]| -> bool {
        for (dst, &val) in out.iter_mut().zip(slice.iter()) {
            let q = (f64::from(val) * QDELTA16_SCALE).round_ties_even();
            if !q.is_finite() || q < f64::from(i32::MIN) || q > f64::from(i32::MAX) {
                return false;
            }
            *dst = q as i64;
        }
        true
    };

    let mut previous = vec![0i64; stride];
    if !quantize_frame(&positions[..stride], &mut previous) {
        return None;
    }
    let q0: Vec<i32> = previous.iter().map(|&v| v as i32).collect();
    let delta_frames = count - 1;
    let plane_len = delta_frames.checked_mul(stride)?;
    let mut split = vec![0u8; plane_len.checked_mul(2)?];
    let mut current = vec![0i64; stride];

    for slot in 0..delta_frames {
        let base = (slot + 1) * stride;
        if !quantize_frame(&positions[base..base + stride], &mut current) {
            return None;
        }
        let plane_off = slot * stride;
        for j in 0..stride {
            let delta = current[j] - previous[j];
            if !(-32767..=32767).contains(&delta) {
                return None;
            }
            let le = (delta as i16).to_le_bytes();
            split[plane_off + j] = le[0];
            split[plane_len + plane_off + j] = le[1];
        }
        std::mem::swap(&mut previous, &mut current);
    }

    Some((q0, split))
}

/// Decode `qdelta16-split-v1` arrays back into `[count, n_atoms, 3]` `f32` positions.
pub fn decode_qdelta16(
    q0: &[i32],
    split: &[u8],
    count: usize,
    n_atoms: usize,
    scale: f64,
) -> Result<Vec<f32>> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(StrucioError::InvalidData(format!(
            "invalid qdelta16 scale {scale}"
        )));
    }
    let stride = n_atoms
        .checked_mul(3)
        .ok_or_else(|| StrucioError::InvalidData("qdelta16 stride overflows usize".to_string()))?;
    if count < 2 || n_atoms == 0 {
        return Err(StrucioError::InvalidData(
            "qdelta16 requires count >= 2 and n_atoms > 0".to_string(),
        ));
    }
    if q0.len() != stride {
        return Err(StrucioError::InvalidData(format!(
            "positions_q0 length mismatch: expected {stride}, got {}",
            q0.len()
        )));
    }
    let delta_frames = count - 1;
    let plane_len = delta_frames
        .checked_mul(stride)
        .ok_or_else(|| StrucioError::InvalidData("qdelta16 plane overflows usize".to_string()))?;
    let expected_split = plane_len
        .checked_mul(2)
        .ok_or_else(|| StrucioError::InvalidData("qdelta16 split overflows usize".to_string()))?;
    if split.len() != expected_split {
        return Err(StrucioError::InvalidData(format!(
            "positions_qdelta_split length mismatch: expected {expected_split}, got {}",
            split.len()
        )));
    }

    let total = count
        .checked_mul(stride)
        .ok_or_else(|| StrucioError::InvalidData("positions length overflows usize".to_string()))?;
    let mut positions = Vec::with_capacity(total);
    let mut acc: Vec<i64> = q0.iter().map(|&v| i64::from(v)).collect();
    for &v in &acc {
        positions.push((v as f64 / scale) as f32);
    }
    for slot in 0..delta_frames {
        let plane_off = slot * stride;
        for j in 0..stride {
            let lo = split[plane_off + j];
            let hi = split[plane_len + plane_off + j];
            let d = i16::from_le_bytes([lo, hi]);
            acc[j] = acc[j].checked_add(i64::from(d)).ok_or_else(|| {
                StrucioError::InvalidData("qdelta16 accumulator overflow".to_string())
            })?;
            positions.push((acc[j] as f64 / scale) as f32);
        }
    }
    Ok(positions)
}

fn push_aligned_bytes(
    bin: &mut Vec<u8>,
    arrays: &mut BTreeMap<String, ArraySliceMeta>,
    name: &str,
    data: &[u8],
    shape: Vec<usize>,
    alignment: usize,
) {
    if alignment > 1 {
        let pad = (alignment - (bin.len() % alignment)) % alignment;
        bin.resize(bin.len() + pad, 0);
    }
    let offset = bin.len();
    bin.extend_from_slice(data);
    arrays.insert(
        name.to_string(),
        ArraySliceMeta {
            offset,
            byte_length: data.len(),
            shape,
        },
    );
}

fn push_f32_le(out: &mut Vec<u8>, values: &[f32]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has no padding bits and any bit pattern is valid as u8;
        // on little-endian targets the in-memory layout matches float32-le.
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        out.reserve(values.len().saturating_mul(4));
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn push_i32_le(out: &mut Vec<u8>, values: &[i32]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: i32 has no padding bits and any bit pattern is valid as u8;
        // on little-endian targets the in-memory layout matches int32-le.
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        out.reserve(values.len().saturating_mul(4));
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn f32_slice_to_le(values: &[f32], out: &mut Vec<u8>) {
    out.clear();
    push_f32_le(out, values);
}

fn i32_slice_to_le(values: &[i32], out: &mut Vec<u8>) {
    out.clear();
    push_i32_le(out, values);
}

fn plan_array(
    cursor: &mut usize,
    arrays: &mut BTreeMap<String, ArraySliceMeta>,
    name: &str,
    byte_length: usize,
    shape: Vec<usize>,
    alignment: usize,
) -> usize {
    let pad = if alignment > 1 {
        (alignment - (*cursor % alignment)) % alignment
    } else {
        0
    };
    *cursor += pad;
    let offset = *cursor;
    *cursor += byte_length;
    arrays.insert(
        name.to_string(),
        ArraySliceMeta {
            offset,
            byte_length,
            shape,
        },
    );
    pad
}

fn validate_batch(batch: &FrameBatchF32, frame_indices: Option<&[i32]>) -> Result<()> {
    let count = batch.count;
    let n_atoms = batch.n_atoms;
    let total_atoms = count
        .checked_mul(n_atoms)
        .ok_or_else(|| StrucioError::InvalidData("batch atom count overflows".to_string()))?;
    let pos_expected = total_atoms
        .checked_mul(3)
        .ok_or_else(|| StrucioError::InvalidData("batch positions size overflows".to_string()))?;
    if batch.positions.len() != pos_expected {
        return Err(StrucioError::InvalidData(format!(
            "batch positions mismatch: expected {pos_expected}, got {}",
            batch.positions.len()
        )));
    }
    let cell_expected = count
        .checked_mul(9)
        .ok_or_else(|| StrucioError::InvalidData("batch cells size overflows".to_string()))?;
    if batch.cells.len() != cell_expected {
        return Err(StrucioError::InvalidData(format!(
            "batch cells mismatch: expected {cell_expected}, got {}",
            batch.cells.len()
        )));
    }
    if batch.numbers.len() != n_atoms {
        return Err(StrucioError::InvalidData(format!(
            "batch numbers mismatch: expected {n_atoms}, got {}",
            batch.numbers.len()
        )));
    }
    if let Some(ref tags) = batch.tags
        && tags.len() != total_atoms
    {
        return Err(StrucioError::InvalidData(format!(
            "batch tags mismatch: expected {total_atoms}, got {}",
            tags.len()
        )));
    }
    if let Some(ref fm) = batch.fixed_mask
        && fm.len() != total_atoms
    {
        return Err(StrucioError::InvalidData(format!(
            "batch fixed_mask mismatch: expected {total_atoms}, got {}",
            fm.len()
        )));
    }
    if batch.energy.len() != count || batch.fmax.len() != count {
        return Err(StrucioError::InvalidData(format!(
            "batch scalar arrays mismatch: expected {count}, got energy={} fmax={}",
            batch.energy.len(),
            batch.fmax.len()
        )));
    }
    if let Some(fi) = frame_indices
        && fi.len() != count
    {
        return Err(StrucioError::InvalidData(format!(
            "frame_indices length mismatch: expected {count}, got {}",
            fi.len()
        )));
    }
    Ok(())
}

/// Encode a fixed-topology `FrameBatchF32` into a `CWB1` payload.
pub fn encode_cwb1(
    batch: &FrameBatchF32,
    meta: &Cwb1Meta<'_>,
    codec: PositionCodec,
) -> Result<Vec<u8>> {
    validate_batch(batch, meta.frame_indices)?;

    let mut symbols = Vec::with_capacity(batch.n_atoms);
    for &z in &batch.numbers {
        if !(0..=118).contains(&z) {
            return Err(StrucioError::InvalidData(format!(
                "invalid atomic number {z} for CWB1 encoding"
            )));
        }
        symbols.push(symbol_for_number(z).to_string());
    }

    let mut arrays = BTreeMap::new();
    let mut cursor = 0usize;

    let qdelta = match codec {
        PositionCodec::Raw => None,
        PositionCodec::QDelta16 => encode_qdelta16(&batch.positions, batch.count, batch.n_atoms),
    };
    let used_qdelta = qdelta.is_some();

    let (pos_pad1, pos_pad2) = if let Some((ref q0, ref split)) = qdelta {
        let p1 = plan_array(
            &mut cursor,
            &mut arrays,
            "positions_q0",
            q0.len().saturating_mul(4),
            vec![batch.n_atoms, 3],
            4,
        );
        let p2 = plan_array(
            &mut cursor,
            &mut arrays,
            "positions_qdelta_split",
            split.len(),
            vec![2, batch.count - 1, batch.n_atoms, 3],
            1,
        );
        (p1, p2)
    } else {
        let p1 = plan_array(
            &mut cursor,
            &mut arrays,
            "positions",
            batch.positions.len().saturating_mul(4),
            vec![batch.count, batch.n_atoms, 3],
            4,
        );
        (p1, 0)
    };

    let fi_pad = meta.frame_indices.map(|fi| {
        plan_array(
            &mut cursor,
            &mut arrays,
            "frame_indices",
            fi.len().saturating_mul(4),
            vec![batch.count],
            4,
        )
    });

    let cells_pad = plan_array(
        &mut cursor,
        &mut arrays,
        "cells",
        batch.cells.len().saturating_mul(4),
        vec![batch.count, 3, 3],
        4,
    );

    let tags_pad = batch.tags.as_ref().map(|tags| {
        plan_array(
            &mut cursor,
            &mut arrays,
            "tags",
            tags.len().saturating_mul(4),
            vec![batch.count, batch.n_atoms],
            4,
        )
    });

    let energy_pad = plan_array(
        &mut cursor,
        &mut arrays,
        "energy",
        batch.energy.len().saturating_mul(4),
        vec![batch.count],
        4,
    );

    let fmax_pad = plan_array(
        &mut cursor,
        &mut arrays,
        "fmax",
        batch.fmax.len().saturating_mul(4),
        vec![batch.count],
        4,
    );

    let fm_pad = batch.fixed_mask.as_ref().map(|fm| {
        plan_array(
            &mut cursor,
            &mut arrays,
            "fixed_mask",
            fm.len(),
            vec![batch.count, batch.n_atoms],
            1,
        )
    });

    let header = Cwb1Header {
        version: 1,
        dtype: "float32-le".to_string(),
        int_dtype: "int32-le".to_string(),
        start: meta.start,
        count: batch.count,
        n_frames_total: meta.n_frames_total,
        n_atoms: batch.n_atoms,
        topology_stable: true,
        path: meta.path.to_string(),
        name: meta.name.to_string(),
        format: meta.format.to_string(),
        symbols,
        numbers: batch.numbers.clone(),
        pbc: batch.pbc,
        arrays,
        nan_means_null: vec!["energy".to_string(), "fmax".to_string()],
        frame_encoding: None,
        positions_encoding: used_qdelta.then(|| QDELTA16_ENCODING.to_string()),
        positions_scale: used_qdelta.then_some(QDELTA16_SCALE),
    };

    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| StrucioError::InvalidData(format!("failed to serialize CWB1 header: {e}")))?;
    let header_len_u32 = u32::try_from(header_bytes.len()).map_err(|_| {
        StrucioError::InvalidData("CWB1 JSON header exceeds u32 length".to_string())
    })?;
    let header_pad = (4 - (header_bytes.len() % 4)) % 4;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + header_pad + cursor);
    out.extend_from_slice(CWB1_MAGIC);
    out.extend_from_slice(&header_len_u32.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.resize(out.len() + header_pad, 0);

    if let Some((q0, split)) = qdelta {
        if pos_pad1 > 0 {
            out.resize(out.len() + pos_pad1, 0);
        }
        push_i32_le(&mut out, &q0);
        if pos_pad2 > 0 {
            out.resize(out.len() + pos_pad2, 0);
        }
        out.extend_from_slice(&split);
    } else {
        if pos_pad1 > 0 {
            out.resize(out.len() + pos_pad1, 0);
        }
        push_f32_le(&mut out, &batch.positions);
    }

    if let (Some(fi), Some(pad)) = (meta.frame_indices, fi_pad) {
        if pad > 0 {
            out.resize(out.len() + pad, 0);
        }
        push_i32_le(&mut out, fi);
    }

    if cells_pad > 0 {
        out.resize(out.len() + cells_pad, 0);
    }
    push_f32_le(&mut out, &batch.cells);

    if let (Some(tags), Some(pad)) = (batch.tags.as_ref(), tags_pad) {
        if pad > 0 {
            out.resize(out.len() + pad, 0);
        }
        push_i32_le(&mut out, tags);
    }

    if energy_pad > 0 {
        out.resize(out.len() + energy_pad, 0);
    }
    push_f32_le(&mut out, &batch.energy);

    if fmax_pad > 0 {
        out.resize(out.len() + fmax_pad, 0);
    }
    push_f32_le(&mut out, &batch.fmax);

    if let (Some(fm), Some(pad)) = (batch.fixed_mask.as_ref(), fm_pad) {
        if pad > 0 {
            out.resize(out.len() + pad, 0);
        }
        out.extend_from_slice(fm);
    }

    Ok(out)
}

/// Encode a variable-topology slice of `Frame`s into a `variable-atoms-v1` `CWB1` payload.
///
/// Mirrors the Python ChemSSH backend layout (`_build_variable_binary_payload`) and
/// frontend parser (`frontend/src/api/structures.ts`).
pub fn encode_cwb1_variable(
    frames: &[strucio_core::Frame],
    meta: &Cwb1Meta<'_>,
) -> Result<Vec<u8>> {
    let count = frames.len();
    if count == 0 {
        return Err(StrucioError::InvalidData(
            "variable CWB1 chunk has no frames".to_string(),
        ));
    }
    if let Some(fi) = meta.frame_indices
        && fi.len() != count
    {
        return Err(StrucioError::InvalidData(format!(
            "frame_indices length mismatch: expected {count}, got {}",
            fi.len()
        )));
    }

    let mut frame_atom_counts = Vec::with_capacity(count);
    let mut total_atoms = 0usize;
    for frame in frames {
        frame.validate()?;
        let n = frame.numbers.len();
        if n == 0 {
            return Err(StrucioError::InvalidData(
                "variable CWB1 does not support empty frames".to_string(),
            ));
        }
        frame_atom_counts.push(i32::try_from(n).map_err(|_| {
            StrucioError::InvalidData(format!("frame atom count {n} exceeds i32"))
        })?);
        total_atoms = total_atoms
            .checked_add(n)
            .ok_or_else(|| StrucioError::InvalidData("variable CWB1 atom count overflows".to_string()))?;
    }

    let mut positions = Vec::with_capacity(total_atoms * 3);
    let mut numbers = Vec::with_capacity(total_atoms);
    let mut tags = Vec::with_capacity(total_atoms);
    let mut fixed_mask = Vec::with_capacity(total_atoms);
    let mut cells = Vec::with_capacity(count * 9);
    let mut pbc = Vec::with_capacity(count * 3);
    let mut energy = Vec::with_capacity(count);
    let mut fmax = Vec::with_capacity(count);

    for frame in frames {
        let n = frame.numbers.len();
        for &v in &frame.positions {
            positions.push(v as f32);
        }
        numbers.extend_from_slice(&frame.numbers);
        if let Some(ref ft) = frame.tags {
            tags.extend_from_slice(ft);
        } else {
            tags.resize(tags.len() + n, 0);
        }
        let base_fm = fixed_mask.len();
        fixed_mask.resize(base_fm + n, 0);
        for idx in frame.fixed_indices() {
            if idx < n {
                fixed_mask[base_fm + idx] = 1;
            }
        }
        let cell = frame.cell.unwrap_or([0.0; 9]);
        for &v in &cell {
            cells.push(v as f32);
        }
        for &b in &frame.pbc {
            pbc.push(u8::from(b));
        }
        energy.push(frame.effective_energy().map(|v| v as f32).unwrap_or(f32::NAN));
        fmax.push(frame.fmax(true).map(|v| v as f32).unwrap_or(f32::NAN));
    }

    let mut arrays = BTreeMap::new();
    let mut bin = Vec::new();
    let mut scratch = Vec::new();

    if let Some(fi) = meta.frame_indices {
        i32_slice_to_le(fi, &mut scratch);
        push_aligned_bytes(&mut bin, &mut arrays, "frame_indices", &scratch, vec![count], 4);
    }
    i32_slice_to_le(&frame_atom_counts, &mut scratch);
    push_aligned_bytes(&mut bin, &mut arrays, "frame_atom_counts", &scratch, vec![count], 4);
    f32_slice_to_le(&positions, &mut scratch);
    push_aligned_bytes(&mut bin, &mut arrays, "positions", &scratch, vec![total_atoms, 3], 4);
    i32_slice_to_le(&numbers, &mut scratch);
    push_aligned_bytes(&mut bin, &mut arrays, "numbers", &scratch, vec![total_atoms], 4);
    i32_slice_to_le(&tags, &mut scratch);
    push_aligned_bytes(&mut bin, &mut arrays, "tags", &scratch, vec![total_atoms], 4);
    push_aligned_bytes(&mut bin, &mut arrays, "fixed_mask", &fixed_mask, vec![total_atoms], 1);
    f32_slice_to_le(&cells, &mut scratch);
    push_aligned_bytes(&mut bin, &mut arrays, "cells", &scratch, vec![count, 3, 3], 4);
    push_aligned_bytes(&mut bin, &mut arrays, "pbc", &pbc, vec![count, 3], 1);
    f32_slice_to_le(&energy, &mut scratch);
    push_aligned_bytes(&mut bin, &mut arrays, "energy", &scratch, vec![count], 4);
    f32_slice_to_le(&fmax, &mut scratch);
    push_aligned_bytes(&mut bin, &mut arrays, "fmax", &scratch, vec![count], 4);

    let header = Cwb1Header {
        version: 1,
        dtype: "float32-le".to_string(),
        int_dtype: "int32-le".to_string(),
        start: meta.start,
        count,
        n_frames_total: meta.n_frames_total,
        n_atoms: 0,
        topology_stable: false,
        path: meta.path.to_string(),
        name: meta.name.to_string(),
        format: meta.format.to_string(),
        symbols: Vec::new(),
        numbers: Vec::new(),
        pbc: [false, false, false],
        arrays,
        nan_means_null: vec!["energy".to_string(), "fmax".to_string()],
        frame_encoding: Some(VARIABLE_ATOMS_ENCODING.to_string()),
        positions_encoding: None,
        positions_scale: None,
    };

    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| StrucioError::InvalidData(format!("failed to serialize variable CWB1 header: {e}")))?;
    let header_len_u32 = u32::try_from(header_bytes.len()).map_err(|_| {
        StrucioError::InvalidData("CWB1 JSON header exceeds u32 length".to_string())
    })?;
    let header_pad = (4 - (header_bytes.len() % 4)) % 4;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + header_pad + bin.len());
    out.extend_from_slice(CWB1_MAGIC);
    out.extend_from_slice(&header_len_u32.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.resize(out.len() + header_pad, 0);
    out.extend_from_slice(&bin);
    Ok(out)
}

fn slice_array<'a>(
    bin: &'a [u8],
    header: &Cwb1Header,
    name: &str,
    expected_shape: &[usize],
    elem_bytes: usize,
) -> Result<&'a [u8]> {
    let meta = header
        .arrays
        .get(name)
        .ok_or_else(|| StrucioError::InvalidData(format!("missing CWB1 array '{name}'")))?;
    if meta.shape != expected_shape {
        return Err(StrucioError::InvalidData(format!(
            "CWB1 array '{name}' shape mismatch: expected {expected_shape:?}, got {:?}",
            meta.shape
        )));
    }
    let expected_len = expected_shape
        .iter()
        .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| StrucioError::InvalidData(format!("CWB1 array '{name}' size overflows")))?;
    if meta.byte_length != expected_len {
        return Err(StrucioError::InvalidData(format!(
            "CWB1 array '{name}' byte_length mismatch: expected {expected_len}, got {}",
            meta.byte_length
        )));
    }
    if elem_bytes >= 4 && !meta.offset.is_multiple_of(4) {
        return Err(StrucioError::InvalidData(format!(
            "CWB1 array '{name}' offset {} is not 4-byte aligned",
            meta.offset
        )));
    }
    let end = meta
        .offset
        .checked_add(meta.byte_length)
        .ok_or_else(|| StrucioError::InvalidData(format!("CWB1 array '{name}' offset overflows")))?;
    bin.get(meta.offset..end).ok_or_else(|| {
        StrucioError::InvalidData(format!("CWB1 array '{name}' exceeds payload bounds"))
    })
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_i32_le(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Strictly decode and validate a `CWB1` binary payload.
pub fn decode_cwb1(bytes: &[u8]) -> Result<DecodedCwb1> {
    if bytes.len() < 8 {
        return Err(StrucioError::InvalidData(
            "CWB1 payload shorter than 8 bytes".to_string(),
        ));
    }
    if &bytes[..4] != CWB1_MAGIC {
        return Err(StrucioError::InvalidData("invalid CWB1 magic bytes".to_string()));
    }
    let header_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(StrucioError::InvalidData(format!(
            "invalid CWB1 header length {header_len}"
        )));
    }
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| StrucioError::InvalidData("CWB1 header length overflows".to_string()))?;
    let header_pad = (4 - (header_len % 4)) % 4;
    let bin_start = header_end
        .checked_add(header_pad)
        .ok_or_else(|| StrucioError::InvalidData("CWB1 binary offset overflows".to_string()))?;
    if bin_start > bytes.len() {
        return Err(StrucioError::InvalidData("truncated CWB1 JSON header".to_string()));
    }

    let header: Cwb1Header = serde_json::from_slice(&bytes[8..header_end])
        .map_err(|e| StrucioError::InvalidData(format!("invalid CWB1 JSON header: {e}")))?;
    if header.version != 1 {
        return Err(StrucioError::InvalidData(format!(
            "unsupported CWB1 version {}",
            header.version
        )));
    }
    if let Some(ref enc) = header.frame_encoding {
        return Err(StrucioError::InvalidData(format!(
            "decode_cwb1 does not support frame_encoding '{enc}'"
        )));
    }
    if header.dtype != "float32-le" || header.int_dtype != "int32-le" {
        return Err(StrucioError::InvalidData(format!(
            "unsupported CWB1 dtypes ({}, {})",
            header.dtype, header.int_dtype
        )));
    }
    if header.symbols.len() != header.n_atoms || header.numbers.len() != header.n_atoms {
        return Err(StrucioError::InvalidData(
            "CWB1 header symbols/numbers length mismatch".to_string(),
        ));
    }

    let bin = &bytes[bin_start..];
    let positions = match header.positions_encoding.as_deref() {
        None => {
            let raw = slice_array(
                bin,
                &header,
                "positions",
                &[header.count, header.n_atoms, 3],
                4,
            )?;
            decode_f32_le(raw)
        }
        Some(QDELTA16_ENCODING) => {
            let scale = header.positions_scale.unwrap_or(QDELTA16_SCALE);
            if header.count < 2 {
                return Err(StrucioError::InvalidData(
                    "CWB1 qdelta16 payload requires count >= 2".to_string(),
                ));
            }
            let q0_bytes = slice_array(bin, &header, "positions_q0", &[header.n_atoms, 3], 4)?;
            let split_bytes = slice_array(
                bin,
                &header,
                "positions_qdelta_split",
                &[2, header.count - 1, header.n_atoms, 3],
                1,
            )?;
            let q0 = decode_i32_le(q0_bytes);
            decode_qdelta16(&q0, split_bytes, header.count, header.n_atoms, scale)?
        }
        Some(other) => {
            return Err(StrucioError::InvalidData(format!(
                "unsupported CWB1 positions_encoding '{other}'"
            )));
        }
    };

    let frame_indices = if header.arrays.contains_key("frame_indices") {
        let raw = slice_array(bin, &header, "frame_indices", &[header.count], 4)?;
        Some(decode_i32_le(raw))
    } else {
        None
    };

    let cells = decode_f32_le(slice_array(bin, &header, "cells", &[header.count, 3, 3], 4)?);
    let tags = if header.arrays.contains_key("tags") {
        Some(decode_i32_le(slice_array(
            bin,
            &header,
            "tags",
            &[header.count, header.n_atoms],
            4,
        )?))
    } else {
        None
    };
    let energy = decode_f32_le(slice_array(bin, &header, "energy", &[header.count], 4)?);
    let fmax = decode_f32_le(slice_array(bin, &header, "fmax", &[header.count], 4)?);
    let fixed_mask = if header.arrays.contains_key("fixed_mask") {
        Some(
            slice_array(
                bin,
                &header,
                "fixed_mask",
                &[header.count, header.n_atoms],
                1,
            )?
            .to_vec(),
        )
    } else {
        None
    };

    Ok(DecodedCwb1 {
        header,
        positions,
        frame_indices,
        cells,
        tags,
        energy,
        fmax,
        fixed_mask,
    })
}

/// Encode the 4-byte `CWS1` stream header.
pub fn encode_cws_header() -> Vec<u8> {
    CWS1_MAGIC.to_vec()
}

fn encode_cws_record(record_type: u8, payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(StrucioError::InvalidData(format!(
            "CWS1 record payload exceeds limit ({} bytes)",
            payload.len()
        )));
    }
    let len_u32 = u32::try_from(payload.len()).map_err(|_| {
        StrucioError::InvalidData("CWS1 record payload overflows u32 length".to_string())
    })?;
    let mut out = Vec::with_capacity(5 + payload.len());
    out.push(record_type);
    out.extend_from_slice(&len_u32.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Encode a `CHUNK` record carrying a complete `CWB1` payload.
/// Build the 5-byte `CWS1` chunk record header (`[type, u32 le length]`) for zero-copy streaming.
pub fn encode_cws_chunk_header(payload_len: usize) -> Result<[u8; 5]> {
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(StrucioError::InvalidData(format!(
            "CWS1 record payload exceeds limit ({payload_len} bytes)"
        )));
    }
    let len_u32 = u32::try_from(payload_len).map_err(|_| {
        StrucioError::InvalidData("CWS1 record payload overflows u32 length".to_string())
    })?;
    let mut hdr = [0u8; 5];
    hdr[0] = CWS_RECORD_CHUNK;
    hdr[1..5].copy_from_slice(&len_u32.to_le_bytes());
    Ok(hdr)
}

pub fn encode_cws_chunk(cwb1_payload: &[u8]) -> Result<Vec<u8>> {
    encode_cws_record(CWS_RECORD_CHUNK, cwb1_payload)
}

/// Encode a terminal `DONE` record carrying JSON metadata.
pub fn encode_cws_done(n_frames: usize) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(&serde_json::json!({ "n_frames": n_frames }))
        .map_err(|e| StrucioError::InvalidData(format!("failed to encode CWS1 DONE: {e}")))?;
    encode_cws_record(CWS_RECORD_DONE, &payload)
}

/// Encode a terminal `ERROR` record carrying `{ "code", "message" }`.
pub fn encode_cws_error(code: &str, message: &str) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(&serde_json::json!({ "code": code, "message": message }))
        .map_err(|e| StrucioError::InvalidData(format!("failed to encode CWS1 ERROR: {e}")))?;
    encode_cws_record(CWS_RECORD_ERROR, &payload)
}

/// Decode a complete `CWS1` stream buffer into ordered records.
pub fn decode_cws_stream(bytes: &[u8]) -> Result<Vec<StreamRecord>> {
    if bytes.len() < 4 || &bytes[..4] != CWS1_MAGIC {
        return Err(StrucioError::InvalidData("invalid CWS1 stream magic".to_string()));
    }
    let mut pos = 4usize;
    let mut records = Vec::new();
    while pos < bytes.len() {
        if pos + 5 > bytes.len() {
            return Err(StrucioError::InvalidData(
                "truncated CWS1 record header".to_string(),
            ));
        }
        let rec_type = bytes[pos];
        let rec_len =
            u32::from_le_bytes([bytes[pos + 1], bytes[pos + 2], bytes[pos + 3], bytes[pos + 4]])
                as usize;
        pos += 5;
        let end = pos
            .checked_add(rec_len)
            .ok_or_else(|| StrucioError::InvalidData("CWS1 record length overflows".to_string()))?;
        let payload = bytes.get(pos..end).ok_or_else(|| {
            StrucioError::InvalidData("truncated CWS1 record payload".to_string())
        })?;
        pos = end;

        match rec_type {
            CWS_RECORD_CHUNK => {
                records.push(StreamRecord::Chunk(payload.to_vec()));
            }
            CWS_RECORD_DONE => {
                let val: serde_json::Value = serde_json::from_slice(payload).map_err(|e| {
                    StrucioError::InvalidData(format!("invalid CWS1 DONE JSON: {e}"))
                })?;
                records.push(StreamRecord::Done(val));
            }
            CWS_RECORD_ERROR => {
                let val: serde_json::Value = serde_json::from_slice(payload).map_err(|e| {
                    StrucioError::InvalidData(format!("invalid CWS1 ERROR JSON: {e}"))
                })?;
                let code = val
                    .get("code")
                    .and_then(|v| v.as_str())
                    .unwrap_or("UNKNOWN")
                    .to_string();
                let message = val
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                records.push(StreamRecord::Error {
                    code,
                    message,
                    raw: val,
                });
            }
            other => {
                return Err(StrucioError::InvalidData(format!(
                    "unknown CWS1 record type {other}"
                )));
            }
        }
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strucio_core::{Constraint, Frame};

    fn make_md_batch(count: usize, step: f64) -> FrameBatchF32 {
        let frames: Vec<Frame> = (0..count)
            .map(|i| Frame {
                numbers: vec![6, 1, 1],
                positions: vec![
                    0.0,
                    0.0,
                    i as f64 * step,
                    0.625,
                    0.25,
                    i as f64 * step,
                    -0.625,
                    0.25,
                    i as f64 * step,
                ],
                cell: Some([10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]),
                pbc: [true, true, true],
                energy: if i == 1 { None } else { Some(-10.5 - i as f64) },
                forces: Some(vec![0.1, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0]),
                tags: Some(vec![0, 1, 2]),
                constraints: if i == 2 {
                    vec![Constraint::FixAtoms { indices: vec![1] }]
                } else {
                    vec![Constraint::FixAtoms { indices: vec![0] }]
                },
                ..Frame::default()
            })
            .collect();
        FrameBatchF32::from_frames(&frames).unwrap()
    }

    #[test]
    fn cwb1_raw_roundtrip_and_alignment() {
        let batch = make_md_batch(3, 0.05);
        let fi = [0i32, 2, 4];
        let meta = Cwb1Meta {
            start: 0,
            n_frames_total: 10,
            path: "/tmp/md.extxyz",
            name: "md.extxyz",
            format: "extxyz",
            frame_indices: Some(&fi),
        };
        let encoded = encode_cwb1(&batch, &meta, PositionCodec::Raw).unwrap();
        assert_eq!(&encoded[..4], b"CWB1");
        let hlen = u32::from_le_bytes(encoded[4..8].try_into().unwrap()) as usize;
        assert_eq!((8 + hlen + (4 - (hlen % 4)) % 4) % 4, 0);

        let decoded = decode_cwb1(&encoded).unwrap();
        assert_eq!(decoded.header.version, 1);
        assert_eq!(decoded.header.count, 3);
        assert_eq!(decoded.header.n_atoms, 3);
        assert_eq!(decoded.header.symbols, vec!["C", "H", "H"]);
        assert_eq!(decoded.header.positions_encoding, None);
        assert_eq!(decoded.frame_indices, Some(vec![0, 2, 4]));
        assert_eq!(decoded.positions, batch.positions);
        assert_eq!(decoded.cells, batch.cells);
        assert_eq!(decoded.tags, Some(vec![0, 1, 2, 0, 1, 2, 0, 1, 2]));
        assert_eq!(decoded.fixed_mask, Some(vec![1, 0, 0, 1, 0, 0, 0, 1, 0]));
        assert!(decoded.energy[1].is_nan());
        assert_eq!(decoded.energy[0], -10.5);
    }

    #[test]
    fn cwb1_omits_optional_tags_and_fixed_mask_when_absent() {
        let frames = vec![Frame {
            numbers: vec![6, 1],
            positions: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            cell: Some([10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]),
            pbc: [true, true, true],
            energy: Some(-1.0),
            ..Frame::default()
        }];
        let batch = FrameBatchF32::from_frames(&frames).unwrap();
        assert!(batch.tags.is_none());
        assert!(batch.fixed_mask.is_none());
        let meta = Cwb1Meta {
            start: 3,
            n_frames_total: 10,
            path: "/tmp/no_opt.extxyz",
            name: "no_opt.extxyz",
            format: "extxyz",
            frame_indices: None,
        };
        let encoded = encode_cwb1(&batch, &meta, PositionCodec::Raw).unwrap();
        let decoded = decode_cwb1(&encoded).unwrap();
        assert!(!decoded.header.arrays.contains_key("tags"));
        assert!(!decoded.header.arrays.contains_key("fixed_mask"));
        assert_eq!(decoded.header.start, 3);
        assert_eq!(decoded.tags, None);
        assert_eq!(decoded.fixed_mask, None);
    }

    #[test]
    fn cwb1_qdelta16_roundtrip_and_fallback() {
        let batch = make_md_batch(5, 0.015);
        let meta = Cwb1Meta {
            start: 10,
            n_frames_total: 20,
            path: "/tmp/md.extxyz",
            name: "md.extxyz",
            format: "extxyz",
            frame_indices: None,
        };
        let encoded = encode_cwb1(&batch, &meta, PositionCodec::QDelta16).unwrap();
        let decoded = decode_cwb1(&encoded).unwrap();
        assert_eq!(
            decoded.header.positions_encoding.as_deref(),
            Some(QDELTA16_ENCODING)
        );
        assert_eq!(decoded.header.positions_scale, Some(QDELTA16_SCALE));
        assert_eq!(decoded.positions.len(), batch.positions.len());
        for (&a, &b) in decoded.positions.iter().zip(batch.positions.iter()) {
            assert!((a - b).abs() <= 0.001, "mismatch {a} vs {b}");
        }

        // Large jump (> 32.767 Å) must transparently fall back to raw f32.
        let big_jump = make_md_batch(2, 50.0);
        let fb = encode_cwb1(&big_jump, &meta, PositionCodec::QDelta16).unwrap();
        let dec_fb = decode_cwb1(&fb).unwrap();
        assert_eq!(dec_fb.header.positions_encoding, None);
        assert_eq!(dec_fb.positions, big_jump.positions);

        // Single frame must fall back to raw f32.
        let single = make_md_batch(1, 0.01);
        let enc_s = encode_cwb1(&single, &meta, PositionCodec::QDelta16).unwrap();
        assert_eq!(decode_cwb1(&enc_s).unwrap().header.positions_encoding, None);
    }

    #[test]
    fn cws1_stream_roundtrip_and_corruption_checks() {
        let batch = make_md_batch(3, 0.01);
        let meta = Cwb1Meta {
            start: 0,
            n_frames_total: 3,
            path: "/tmp/a.extxyz",
            name: "a.extxyz",
            format: "extxyz",
            frame_indices: None,
        };
        let chunk = encode_cwb1(&batch, &meta, PositionCodec::QDelta16).unwrap();
        let mut stream = encode_cws_header();
        stream.extend_from_slice(&encode_cws_chunk(&chunk).unwrap());
        stream.extend_from_slice(&encode_cws_done(3).unwrap());
        stream.extend_from_slice(&encode_cws_error("IO_ERR", "disk full").unwrap());

        let records = decode_cws_stream(&stream).unwrap();
        assert_eq!(records.len(), 3);
        match &records[0] {
            StreamRecord::Chunk(payload) => {
                assert_eq!(decode_cwb1(payload).unwrap().header.count, 3);
            }
            _ => panic!("expected chunk"),
        }
        assert!(matches!(records[1], StreamRecord::Done(_)));
        match &records[2] {
            StreamRecord::Error { code, message, .. } => {
                assert_eq!(code, "IO_ERR");
                assert_eq!(message, "disk full");
            }
            _ => panic!("expected error"),
        }

        // Truncated stream and bad magic must fail cleanly.
        assert!(decode_cws_stream(&stream[..stream.len() - 3]).is_err());
        assert!(decode_cws_stream(b"BAD!").is_err());
        assert!(decode_cwb1(b"CWB1\x01\x00\x00\x00").is_err());
    }

    #[test]
    fn cwb1_variable_atoms_encoding_layout() {
        let mut f0 = strucio_core::Frame::new(vec![1, 8], vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        f0.pbc = [true, true, true];
        f0.energy = Some(-5.5);
        f0.forces = Some(vec![0.3, 0.4, 0.0, 0.0, 0.0, 0.0]);
        f0.constraints.push(strucio_core::Constraint::FixAtoms { indices: vec![1] });

        let mut f1 = strucio_core::Frame::new(vec![6], vec![2.0, 3.0, 4.0]).unwrap();
        f1.pbc = [false, false, false];
        // energy=None, free_energy=Some(-2.25) -> effective_energy falls back to free_energy
        f1.free_energy = Some(-2.25);

        let mut f2 = strucio_core::Frame::new(vec![7], vec![0.0, 1.0, 2.0]).unwrap();
        f2.pbc = [false, false, false];
        // both energy and forces None -> NaN in wire payload

        let idx = [0i32, 3i32, 5i32];
        let meta = Cwb1Meta {
            start: 0,
            n_frames_total: 6,
            path: "/tmp/var.extxyz",
            name: "var.extxyz",
            format: "extxyz",
            frame_indices: Some(&idx),
        };
        let bytes = encode_cwb1_variable(&[f0, f1, f2], &meta).unwrap();
        assert!(bytes.starts_with(CWB1_MAGIC));
        assert!(decode_cwb1(&bytes).is_err(), "fixed-topology decode_cwb1 must reject variable-atoms-v1");
        let hlen = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let header: Cwb1Header = serde_json::from_slice(&bytes[8..8 + hlen]).unwrap();
        assert_eq!(header.frame_encoding.as_deref(), Some(VARIABLE_ATOMS_ENCODING));
        assert_eq!(header.n_atoms, 0);
        assert!(!header.topology_stable);
        assert!(header.symbols.is_empty());
        assert!(header.numbers.is_empty());
        assert_eq!(header.pbc, [false, false, false]);
        assert_eq!(header.arrays["frame_atom_counts"].shape, vec![3]);
        assert_eq!(header.arrays["positions"].shape, vec![4, 3]);
        assert_eq!(header.arrays["numbers"].shape, vec![4]);
        assert_eq!(header.arrays["tags"].shape, vec![4]);
        assert_eq!(header.arrays["fixed_mask"].shape, vec![4]);
        assert_eq!(header.arrays["cells"].shape, vec![3, 3, 3]);
        assert_eq!(header.arrays["pbc"].shape, vec![3, 3]);
        assert_eq!(header.arrays["energy"].shape, vec![3]);
        assert_eq!(header.arrays["fmax"].shape, vec![3]);
        assert_eq!(header.arrays["frame_indices"].shape, vec![3]);

        let hpad = (4 - (hlen % 4)) % 4;
        let bin = &bytes[8 + hlen + hpad..];
        for (name, spec) in &header.arrays {
            assert!(spec.offset + spec.byte_length <= bin.len(), "{name} out of bounds");
            if !matches!(name.as_str(), "fixed_mask" | "pbc") {
                assert_eq!(spec.offset % 4, 0, "{name} not 4-byte aligned");
            }
        }
        let fm = &header.arrays["fixed_mask"];
        assert_eq!(&bin[fm.offset..fm.offset + fm.byte_length], &[0, 1, 0, 0]);
        let en = &header.arrays["energy"];
        let e0 = f32::from_le_bytes(bin[en.offset..en.offset + 4].try_into().unwrap());
        let e1 = f32::from_le_bytes(bin[en.offset + 4..en.offset + 8].try_into().unwrap());
        let e2 = f32::from_le_bytes(bin[en.offset + 8..en.offset + 12].try_into().unwrap());
        assert!((e0 - (-5.5)).abs() < 1e-6);
        assert!((e1 - (-2.25)).abs() < 1e-6);
        assert!(e2.is_nan());
        let fx = &header.arrays["fmax"];
        let fx0 = f32::from_le_bytes(bin[fx.offset..fx.offset + 4].try_into().unwrap());
        let fx1 = f32::from_le_bytes(bin[fx.offset + 4..fx.offset + 8].try_into().unwrap());
        // Atom 1 is fixed, atom 0 has force norm 0.5
        assert!((fx0 - 0.5).abs() < 1e-6);
        assert!(fx1.is_nan());

        // Reject mixed empty + non-empty frame chunk and invalid frame lengths.
        let empty = strucio_core::Frame::new(vec![], vec![]).unwrap();
        let valid = strucio_core::Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        let meta2 = Cwb1Meta {
            start: 0,
            n_frames_total: 2,
            path: "/tmp/var.extxyz",
            name: "var.extxyz",
            format: "extxyz",
            frame_indices: None,
        };
        assert!(encode_cwb1_variable(&[empty, valid], &meta2).is_err());
    }
}
