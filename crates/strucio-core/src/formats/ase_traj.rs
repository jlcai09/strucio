//! ASE `.traj` (ULM v3) O(1) random-access reader and streaming writer.
//!
//! Matches ASE's `ase.io.ulm` v3 binary specification:
//! - `0..8`: magic `b"- of Ulm"` (also accepts legacy `b"AFFormat"` on read)
//! - `8..24`: 16-byte space-padded ASCII tag (`b"ASE-Trajectory  "`)
//! - `24..32`: `i64` LE format version (`3`)
//! - `32..40`: `i64` LE item count (`nitems`)
//! - `40..48`: `i64` LE offset table position (`pos0`, initially `48`)
//! - At `pos0`: `nitems` × `i64` LE offsets to frame JSON blocks (`i64 json_len` + UTF-8 JSON)
//! - Ndarray payloads are 8-byte aligned (padded with `b'#'`) and referenced by keys ending in `.`
//!   with value `{"ndarray": [shape, dtype_name, byte_offset]}`.
//! - Legacy pickle `.traj` files are explicitly rejected with `UnsupportedFormat { fallback: "ase" }`.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::detect::is_legacy_pickle_traj_header;
use crate::error::{Result, StrucioError};
use crate::io::{CancelToken, ParseWarning, ScanReport, read_at_exact};
use crate::metrics::compute_fmax;
use crate::model::{
    ArrayData, Constraint, FormatKind, Frame, FrameBatchF32, MetaValue,
    fixed_indices_for_constraints,
};

const ULM_MAGIC: &[u8; 8] = b"- of Ulm";
const ULM_ALT_MAGIC: &[u8; 8] = b"AFFormat";
const ULM_TRAJ_TAG: &[u8; 16] = b"ASE-Trajectory  ";
const ULM_VERSION: i64 = 3;
const ULM_HEADER_BYTES: u64 = 48;
const ULM_N1: usize = 42;
const MAX_JSON_BYTES: usize = 64 * 1024 * 1024;
const MAX_ARRAY_BYTES: usize = 1024 * 1024 * 1024;

#[derive(Debug, Clone)]
struct SharedHeader {
    pbc: [bool; 3],
    numbers: Vec<i32>,
    masses: Option<Vec<f64>>,
    constraints: Vec<Constraint>,
}

/// Indexed O(1) random-access reader for ASE ULM v3 `.traj` files.
#[derive(Debug)]
pub struct AseTrajReader {
    path: PathBuf,
    file: File,
    file_len: u64,
    offsets: Vec<u64>,
    header0: Option<SharedHeader>,
    report: ScanReport,
}

impl AseTrajReader {
    /// Open and validate an ASE `.traj` file, loading its offset table and shared frame-0 header.
    pub fn open<P: AsRef<Path>>(path: P, cancel: Option<&CancelToken>) -> Result<Self> {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let file_len = file
            .metadata()
            .map_err(|e| StrucioError::io(&path, e))?
            .len();

        let mut report = ScanReport::default();
        if file_len == 0 {
            report.scan_completed = true;
            return Ok(Self {
                path,
                file,
                file_len,
                offsets: Vec::new(),
                header0: None,
                report,
            });
        }

        // Check for legacy pickle `.traj` header before asserting ULM magic.
        let probe_len = usize::try_from(file_len.min(128)).unwrap_or(128);
        let mut head = vec![0u8; probe_len];
        read_at_exact(&file, 0, &mut head).map_err(|e| StrucioError::io(&path, e))?;

        if is_legacy_pickle_traj_header(&head) {
            return Err(StrucioError::unsupported(
                "pickle_traj",
                "legacy pickle ASE .traj is not supported for safety/performance reasons",
                Some("ase"),
            ));
        }

        if file_len < ULM_HEADER_BYTES {
            return Err(StrucioError::parse(
                "ase_traj",
                "header",
                format!("file too short for ULM header ({file_len} bytes)"),
            ));
        }

        let magic = &head[0..8];
        if magic != ULM_MAGIC && magic != ULM_ALT_MAGIC {
            return Err(StrucioError::parse(
                "ase_traj",
                "header",
                "invalid ULM magic header (expected '- of Ulm' or 'AFFormat')",
            ));
        }

        let tag_str = std::str::from_utf8(&head[8..24]).unwrap_or("").trim();
        if !tag_str.is_empty() && tag_str != "ASE-Trajectory" {
            return Err(StrucioError::parse(
                "ase_traj",
                "header",
                format!("unexpected ULM tag '{tag_str}' (expected 'ASE-Trajectory')"),
            ));
        }

        let version = read_i64_le(&head[24..32]);
        if version != ULM_VERSION {
            return Err(StrucioError::unsupported(
                format!("ulm_v{version}"),
                format!("only ULM format version {ULM_VERSION} is supported"),
                Some("ase"),
            ));
        }

        let nitems_raw = read_i64_le(&head[32..40]);
        let pos0_raw = read_i64_le(&head[40..48]);
        if nitems_raw < 0 || pos0_raw < 0 {
            return Err(StrucioError::parse(
                "ase_traj",
                "header",
                "negative nitems or offset table position in ULM header",
            ));
        }
        let nitems = usize::try_from(nitems_raw).map_err(|_| {
            StrucioError::parse("ase_traj", "header", "nitems overflows usize")
        })?;
        let pos0 = pos0_raw as u64;

        let mut offsets = Vec::new();
        if nitems > 0 {
            let table_bytes = nitems.checked_mul(8).ok_or_else(|| {
                StrucioError::parse("ase_traj", "offsets", "offset table size overflows usize")
            })?;
            let table_end = pos0.checked_add(table_bytes as u64).ok_or_else(|| {
                StrucioError::parse("ase_traj", "offsets", "offset table end overflows u64")
            })?;
            if table_end > file_len {
                return Err(StrucioError::parse(
                    "ase_traj",
                    "offsets",
                    format!(
                        "ULM offset table ({pos0}..{table_end}) exceeds file length ({file_len})"
                    ),
                ));
            }
            let mut raw = Vec::new();
            raw.try_reserve_exact(table_bytes).map_err(|_| {
                StrucioError::parse("ase_traj", "offsets", "failed to allocate offset table")
            })?;
            raw.resize(table_bytes, 0);
            read_at_exact(&file, pos0, &mut raw).map_err(|e| StrucioError::io(&path, e))?;

            offsets.try_reserve_exact(nitems).map_err(|_| {
                StrucioError::parse("ase_traj", "offsets", "failed to allocate offsets vec")
            })?;
            for i in 0..nitems {
                if let Some(tok) = cancel
                    && i % 4096 == 0
                {
                    tok.check()?;
                }
                let off_raw = read_i64_le(&raw[i * 8..(i + 1) * 8]);
                if off_raw < 0 {
                    report.file_incomplete = true;
                    report.warnings.push(ParseWarning {
                        code: "TRUNCATED_FRAME",
                        message: format!("frame {i} has unset offset ({off_raw}); stopping index"),
                    });
                    break;
                }
                let off = off_raw as u64;
                if off.saturating_add(8) > file_len {
                    report.file_incomplete = true;
                    report.warnings.push(ParseWarning {
                        code: "TRUNCATED_FRAME",
                        message: format!("frame {i} offset {off} exceeds file length {file_len}"),
                    });
                    break;
                }
                offsets.push(off);
            }
        }

        let mut this = Self {
            path,
            file,
            file_len,
            offsets,
            header0: None,
            report,
        };

        if !this.offsets.is_empty() {
            if let Some(tok) = cancel {
                tok.check()?;
            }
            let doc0 = this.read_item_json(0)?;
            let little_endian = is_little_endian(&doc0);
            if doc0.contains_key("numbers.") || doc0.contains_key("numbers") {
                this.header0 = Some(parse_shared_header(
                    &this.file,
                    this.file_len,
                    &this.path,
                    &doc0,
                    little_endian,
                )?);
            }
        }

        this.report.scan_completed = true;
        Ok(this)
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::AseTraj
    }

    pub fn report(&self) -> &ScanReport {
        &self.report
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn read_item_json_into(&self, idx: usize, buf: &mut Vec<u8>) -> Result<Map<String, Value>> {
        let off = self.offsets[idx];
        let mut len_buf = [0u8; 8];
        read_at_exact(&self.file, off, &mut len_buf).map_err(|e| StrucioError::io(&self.path, e))?;
        let json_len_raw = read_i64_le(&len_buf);
        if json_len_raw < 0 {
            return Err(StrucioError::parse(
                "ase_traj",
                format!("frame {idx}"),
                format!("negative JSON length {json_len_raw}"),
            ));
        }
        let json_len = usize::try_from(json_len_raw).map_err(|_| {
            StrucioError::parse("ase_traj", format!("frame {idx}"), "JSON length overflows usize")
        })?;
        if json_len > MAX_JSON_BYTES {
            return Err(StrucioError::parse(
                "ase_traj",
                format!("frame {idx}"),
                format!("JSON block length {json_len} exceeds safety limit {MAX_JSON_BYTES}"),
            ));
        }
        let json_start = off.checked_add(8).ok_or_else(|| {
            StrucioError::parse("ase_traj", format!("frame {idx}"), "JSON offset overflow")
        })?;
        let json_end = json_start.checked_add(json_len as u64).ok_or_else(|| {
            StrucioError::parse("ase_traj", format!("frame {idx}"), "JSON end overflow")
        })?;
        if json_end > self.file_len {
            return Err(StrucioError::parse(
                "ase_traj",
                format!("frame {idx}"),
                format!("JSON block ({json_start}..{json_end}) exceeds file length {}", self.file_len),
            ));
        }
        if buf.len() < json_len {
            buf.try_reserve_exact(json_len - buf.len()).map_err(|_| {
                StrucioError::parse("ase_traj", format!("frame {idx}"), "JSON buffer allocation failed")
            })?;
        }
        buf.resize(json_len, 0);
        read_at_exact(&self.file, json_start, buf)
            .map_err(|e| StrucioError::io(&self.path, e))?;
        let val: Value = serde_json::from_slice(buf).map_err(|e| {
            StrucioError::parse("ase_traj", format!("frame {idx}"), format!("invalid JSON: {e}"))
        })?;
        match val {
            Value::Object(m) => Ok(m),
            _ => Err(StrucioError::parse(
                "ase_traj",
                format!("frame {idx}"),
                "ULM frame JSON must be an object",
            )),
        }
    }

    fn read_item_json(&self, idx: usize) -> Result<Map<String, Value>> {
        let mut buf = Vec::new();
        self.read_item_json_into(idx, &mut buf)
    }

    /// Read a single frame by index (supports Python-style negative indexing).
    pub fn read_frame(&self, index: i64) -> Result<Frame> {
        let len = self.offsets.len() as i64;
        let idx = if index < 0 { len + index } else { index };
        if idx < 0 || idx >= len {
            return Err(StrucioError::IndexOutOfBounds {
                index,
                len: self.offsets.len(),
            });
        }
        let i = idx as usize;
        let doc = self.read_item_json(i)?;
        let little_endian = is_little_endian(&doc);

        let (pbc, numbers, masses, constraints) =
            if doc.contains_key("numbers.") || doc.contains_key("numbers") {
                let h = parse_shared_header(&self.file, self.file_len, &self.path, &doc, little_endian)?;
                (h.pbc, h.numbers, h.masses, h.constraints)
            } else if let Some(ref h0) = self.header0 {
                (
                    h0.pbc,
                    h0.numbers.clone(),
                    h0.masses.clone(),
                    h0.constraints.clone(),
                )
            } else {
                return Err(StrucioError::parse(
                    "ase_traj",
                    format!("frame {i}"),
                    "frame missing atomic numbers and no shared header found",
                ));
            };

        let n_atoms = numbers.len();
        let positions = read_f64_field(
            &self.file,
            self.file_len,
            &self.path,
            &doc,
            "positions",
            little_endian,
            Some(&[n_atoms, 3]),
        )?
        .ok_or_else(|| {
            StrucioError::parse("ase_traj", format!("frame {i}"), "missing positions")
        })?;

        let cell = read_cell_field(&self.file, self.file_len, &self.path, &doc, little_endian)?;
        let tags = read_i32_field(&self.file, self.file_len, &self.path, &doc, "tags", little_endian, n_atoms)?;
        let velocities = read_f64_field(
            &self.file,
            self.file_len,
            &self.path,
            &doc,
            "velocities",
            little_endian,
            Some(&[n_atoms, 3]),
        )?;
        let momenta = read_f64_field(
            &self.file,
            self.file_len,
            &self.path,
            &doc,
            "momenta",
            little_endian,
            Some(&[n_atoms, 3]),
        )?;
        let magmoms = read_f64_field(
            &self.file,
            self.file_len,
            &self.path,
            &doc,
            "magmoms",
            little_endian,
            Some(&[n_atoms]),
        )?;
        let charges = read_f64_field(
            &self.file,
            self.file_len,
            &self.path,
            &doc,
            "charges",
            little_endian,
            Some(&[n_atoms]),
        )?;

        let mut energy = None;
        let mut free_energy = None;
        let mut forces = None;
        let mut stress = None;
        if let Some(calc) = doc.get("calculator.").and_then(Value::as_object) {
            let calc_le = calc
                .get("_little_endian")
                .and_then(Value::as_bool)
                .unwrap_or(little_endian);
            energy = calc.get("energy").and_then(Value::as_f64);
            free_energy = calc.get("free_energy").and_then(Value::as_f64);
            forces = read_f64_field(
                &self.file,
                self.file_len,
                &self.path,
                calc,
                "forces",
                calc_le,
                Some(&[n_atoms, 3]),
            )?;
            stress = read_stress_field(&self.file, self.file_len, &self.path, calc, calc_le)?;
        }

        let mut info = BTreeMap::new();
        if let Some(info_obj) = doc.get("info").and_then(Value::as_object) {
            for (k, v) in info_obj {
                info.insert(k.clone(), json_to_meta(v));
            }
        }

        let arrays = read_custom_arrays(&self.file, self.file_len, &self.path, &doc, little_endian, n_atoms)?;

        let frame = Frame {
            numbers,
            positions,
            cell,
            pbc,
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

    /// Fast scalar column extraction of `calculator.energy` across all frames without loading positions.
    pub fn energies(&self, cancel: Option<&CancelToken>) -> Result<Vec<Option<f64>>> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.offsets.len())
            .map_err(|_| StrucioError::InvalidData("energy buffer allocation failed".to_string()))?;
        for i in 0..self.offsets.len() {
            if let Some(tok) = cancel
                && i % 256 == 0
            {
                tok.check()?;
            }
            let doc = self.read_item_json(i)?;
            let e = doc
                .get("calculator.")
                .and_then(Value::as_object)
                .and_then(|c| c.get("energy"))
                .and_then(Value::as_f64);
            out.push(e);
        }
        Ok(out)
    }

    /// Fast scalar column extraction of `calculator.free_energy` across all frames.
    pub fn free_energies(&self, cancel: Option<&CancelToken>) -> Result<Vec<Option<f64>>> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.offsets.len())
            .map_err(|_| StrucioError::InvalidData("free_energy buffer allocation failed".to_string()))?;
        for i in 0..self.offsets.len() {
            if let Some(tok) = cancel
                && i % 256 == 0
            {
                tok.check()?;
            }
            let doc = self.read_item_json(i)?;
            let fe = doc
                .get("calculator.")
                .and_then(Value::as_object)
                .and_then(|c| c.get("free_energy"))
                .and_then(Value::as_f64);
            out.push(fe);
        }
        Ok(out)
    }

    /// Fast batch reader returning a fixed-topology `FrameBatchF32` for `CWB1`/`CWS1` streaming.
    ///
    /// Reuses scratch buffers across frames, narrows positions directly from raw LE bytes to `f32`,
    /// computes `fmax` directly from raw LE force bytes without allocating `Vec<f64>`, and skips
    /// unused fields (`velocities`, `momenta`, `magmoms`, `charges`, `stress`, `info`, `arrays`).
    /// Returns `Ok(None)` if `indices` is empty or topology (`numbers`, `pbc`) varies across frames.
    pub fn read_batch_f32(&self, indices: &[usize], exclude_fixed: bool) -> Result<Option<FrameBatchF32>> {
        let count = indices.len();
        if count == 0 {
            return Ok(None);
        }
        for &i in indices {
            if i >= self.offsets.len() {
                return Err(StrucioError::IndexOutOfBounds {
                    index: i as i64,
                    len: self.offsets.len(),
                });
            }
        }

        let mut json_buf = Vec::new();
        let mut pos_raw_buf = Vec::new();
        let mut frc_raw_buf = Vec::new();

        // First pass: resolve topology from indices[0].
        let first_doc = self.read_item_json_into(indices[0], &mut json_buf)?;
        let first_le = is_little_endian(&first_doc);
        let (first_numbers, first_pbc, first_fixed): (Vec<i32>, [bool; 3], Vec<usize>) =
            if first_doc.contains_key("numbers.") || first_doc.contains_key("numbers") {
                let h = parse_shared_header(&self.file, self.file_len, &self.path, &first_doc, first_le)?;
                let fx = if exclude_fixed && !h.constraints.is_empty() {
                    fixed_indices_for_constraints(&h.constraints, h.numbers.len())
                } else {
                    Vec::new()
                };
                (h.numbers, h.pbc, fx)
            } else if let Some(ref h0) = self.header0 {
                let fx = if exclude_fixed && !h0.constraints.is_empty() {
                    fixed_indices_for_constraints(&h0.constraints, h0.numbers.len())
                } else {
                    Vec::new()
                };
                (h0.numbers.clone(), h0.pbc, fx)
            } else {
                return Err(StrucioError::parse(
                    "ase_traj",
                    format!("frame {}", indices[0]),
                    "frame missing atomic numbers and no shared header found",
                ));
            };

        for (i, &z) in first_numbers.iter().enumerate() {
            if !(0..=118).contains(&z) {
                return Err(StrucioError::InvalidData(format!(
                    "atomic number {z} at atom {i} is outside valid range 0..=118"
                )));
            }
        }
        let n_atoms = first_numbers.len();
        let pos_stride = n_atoms
            .checked_mul(3)
            .ok_or_else(|| StrucioError::InvalidData("batch atom count overflow".to_string()))?;
        let total_atoms = count
            .checked_mul(n_atoms)
            .ok_or_else(|| StrucioError::InvalidData("batch atom count overflow".to_string()))?;
        let total_pos = total_atoms
            .checked_mul(3)
            .ok_or_else(|| StrucioError::InvalidData("batch positions capacity overflow".to_string()))?;
        let total_cells = count
            .checked_mul(9)
            .ok_or_else(|| StrucioError::InvalidData("batch cells capacity overflow".to_string()))?;

        let header0_fixed = if exclude_fixed {
            self.header0
                .as_ref()
                .filter(|h0| !h0.constraints.is_empty())
                .map(|h0| fixed_indices_for_constraints(&h0.constraints, h0.numbers.len()))
        } else {
            None
        };

        let mut positions = vec![0.0f32; total_pos];
        let mut cells = vec![0.0f32; total_cells];
        let mut energy = Vec::with_capacity(count);
        let mut fmax = Vec::with_capacity(count);
        let mut tags: Option<Vec<i32>> = None;
        let mut fixed_mask: Option<Vec<u8>> = None;
        let mut fixed_flags_scratch;

        for (slot, &frame_idx) in indices.iter().enumerate() {
            let own_doc;
            let doc = if slot == 0 {
                &first_doc
            } else {
                own_doc = self.read_item_json_into(frame_idx, &mut json_buf)?;
                &own_doc
            };
            let little_endian = is_little_endian(doc);

            let frame_fixed: &[usize] = if slot == 0 {
                &first_fixed
            } else if doc.contains_key("numbers.") || doc.contains_key("numbers") {
                let h = parse_shared_header(&self.file, self.file_len, &self.path, doc, little_endian)?;
                if h.numbers != first_numbers || h.pbc != first_pbc {
                    return Ok(None);
                }
                if exclude_fixed && !h.constraints.is_empty() {
                    fixed_flags_scratch = fixed_indices_for_constraints(&h.constraints, n_atoms);
                    &fixed_flags_scratch
                } else {
                    &[]
                }
            } else if let Some(ref h0) = self.header0 {
                if h0.numbers != first_numbers || h0.pbc != first_pbc {
                    return Ok(None);
                }
                header0_fixed.as_deref().unwrap_or(&[])
            } else {
                return Err(StrucioError::parse(
                    "ase_traj",
                    format!("frame {frame_idx}"),
                    "frame missing atomic numbers and no shared header found",
                ));
            };

            // Positions -> direct f32 into output slice.
            let pos_dst = &mut positions[slot * pos_stride..(slot + 1) * pos_stride];
            if let Some(v) = doc.get("positions.") {
                let meta = parse_ndarray_meta(v)?;
                if meta.shape.as_slice() != [n_atoms, 3] {
                    return Err(StrucioError::parse(
                        "ase_traj",
                        "positions",
                        format!("shape mismatch: expected [{n_atoms}, 3], got {:?}", meta.shape),
                    ));
                }
                match (meta.dtype.as_str(), little_endian) {
                    ("float64" | "<f8", true) => {
                        read_ndarray_bytes_into(
                            &self.file,
                            self.file_len,
                            &self.path,
                            &meta,
                            8,
                            &mut pos_raw_buf,
                        )?;
                        for (dst, ch) in pos_dst.iter_mut().zip(pos_raw_buf.chunks_exact(8)) {
                            *dst = f64::from_le_bytes(ch.try_into().unwrap()) as f32;
                        }
                    }
                    ("float32" | "<f4", true) => {
                        read_ndarray_bytes_into(
                            &self.file,
                            self.file_len,
                            &self.path,
                            &meta,
                            4,
                            &mut pos_raw_buf,
                        )?;
                        for (dst, ch) in pos_dst.iter_mut().zip(pos_raw_buf.chunks_exact(4)) {
                            *dst = f32::from_le_bytes(ch.try_into().unwrap());
                        }
                    }
                    _ => {
                        let vals = read_f64_vec_from_meta(&self.file, self.file_len, &self.path, &meta, little_endian)?;
                        for (dst, val) in pos_dst.iter_mut().zip(vals) {
                            *dst = val as f32;
                        }
                    }
                }
            } else {
                let vals = read_f64_field(
                    &self.file,
                    self.file_len,
                    &self.path,
                    doc,
                    "positions",
                    little_endian,
                    Some(&[n_atoms, 3]),
                )?
                .ok_or_else(|| {
                    StrucioError::parse("ase_traj", format!("frame {frame_idx}"), "missing positions")
                })?;
                for (dst, val) in pos_dst.iter_mut().zip(vals) {
                    *dst = val as f32;
                }
            }

            // Cell.
            let cell = read_cell_field(&self.file, self.file_len, &self.path, doc, little_endian)?;
            if let Some(c) = cell
                && c.iter().any(|v| !v.is_finite())
            {
                return Err(StrucioError::InvalidData(
                    "cell contains non-finite values".to_string(),
                ));
            }
            let c_vals = cell.unwrap_or([0.0; 9]);
            let cell_dst = &mut cells[slot * 9..(slot + 1) * 9];
            for (dst, v) in cell_dst.iter_mut().zip(c_vals) {
                *dst = v as f32;
            }

            // Tags (only allocated if any frame provides tags).
            if doc.contains_key("tags.") || doc.contains_key("tags") {
                if let Some(t) = read_i32_field(&self.file, self.file_len, &self.path, doc, "tags", little_endian, n_atoms)? {
                    if t.len() != n_atoms {
                        return Err(StrucioError::parse(
                            "ase_traj",
                            "tags",
                            format!("length mismatch: expected {n_atoms}, got {}", t.len()),
                        ));
                    }
                    let buf = tags.get_or_insert_with(|| vec![0i32; total_atoms]);
                    buf[slot * n_atoms..(slot + 1) * n_atoms].copy_from_slice(&t);
                }
            }

            // Fixed mask (only allocated if any frame has fixed atoms).
            if !frame_fixed.is_empty() {
                let buf = fixed_mask.get_or_insert_with(|| vec![0u8; total_atoms]);
                let base = slot * n_atoms;
                for &idx in frame_fixed {
                    if idx < n_atoms {
                        buf[base + idx] = 1;
                    }
                }
            }

            // Energy + fmax directly from raw LE bytes.
            let mut e_val: Option<f64> = None;
            let mut fmax_val: Option<f64> = None;
            if let Some(calc) = doc.get("calculator.").and_then(Value::as_object) {
                let calc_le = calc
                    .get("_little_endian")
                    .and_then(Value::as_bool)
                    .unwrap_or(little_endian);
                let e = calc.get("energy").and_then(Value::as_f64);
                let fe = calc.get("free_energy").and_then(Value::as_f64);
                e_val = e.or(fe);

                if let Some(fv) = calc.get("forces.") {
                    let meta = parse_ndarray_meta(fv)?;
                    if meta.shape.as_slice() != [n_atoms, 3] {
                        return Err(StrucioError::parse(
                            "ase_traj",
                            "forces",
                            format!("shape mismatch: expected [{n_atoms}, 3], got {:?}", meta.shape),
                        ));
                    }
                    fmax_val = match (meta.dtype.as_str(), calc_le) {
                        ("float64" | "<f8", true) => {
                            read_ndarray_bytes_into(
                                &self.file,
                                self.file_len,
                                &self.path,
                                &meta,
                                8,
                                &mut frc_raw_buf,
                            )?;
                            compute_fmax_from_raw_f64_le(&frc_raw_buf, n_atoms, frame_fixed)
                        }
                        ("float32" | "<f4", true) => {
                            read_ndarray_bytes_into(
                                &self.file,
                                self.file_len,
                                &self.path,
                                &meta,
                                4,
                                &mut frc_raw_buf,
                            )?;
                            compute_fmax_from_raw_f32_le(&frc_raw_buf, n_atoms, frame_fixed)
                        }
                        _ => {
                            let forces = read_f64_vec_from_meta(
                                &self.file,
                                self.file_len,
                                &self.path,
                                &meta,
                                calc_le,
                            )?;
                            compute_fmax(&forces, n_atoms, frame_fixed)
                        }
                    };
                } else if calc.contains_key("forces")
                    && let Some(forces) = read_f64_field(
                        &self.file,
                        self.file_len,
                        &self.path,
                        calc,
                        "forces",
                        calc_le,
                        Some(&[n_atoms, 3]),
                    )?
                {
                    fmax_val = compute_fmax(&forces, n_atoms, frame_fixed);
                }
            }
            energy.push(e_val.map(|v| v as f32).unwrap_or(f32::NAN));
            fmax.push(fmax_val.map(|v| v as f32).unwrap_or(f32::NAN));
        }

        Ok(Some(FrameBatchF32 {
            count,
            n_atoms,
            positions,
            cells,
            tags,
            fixed_mask,
            energy,
            fmax,
            numbers: first_numbers,
            pbc: first_pbc,
        }))
    }

    /// Compute `fmax` across all frames using the shared fixed-atom exclusion semantics.
    pub fn fmax_all(&self, exclude_fixed: bool, cancel: Option<&CancelToken>) -> Result<Vec<Option<f64>>> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.offsets.len())
            .map_err(|_| StrucioError::InvalidData("fmax buffer allocation failed".to_string()))?;
        for i in 0..self.offsets.len() {
            if let Some(tok) = cancel
                && i % 64 == 0
            {
                tok.check()?;
            }
            let doc = self.read_item_json(i)?;
            let le = is_little_endian(&doc);
            let Some(calc) = doc.get("calculator.").and_then(Value::as_object) else {
                out.push(None);
                continue;
            };
            let calc_le = calc
                .get("_little_endian")
                .and_then(Value::as_bool)
                .unwrap_or(le);
            let Some(forces) = read_f64_field(
                &self.file,
                self.file_len,
                &self.path,
                calc,
                "forces",
                calc_le,
                None,
            )?
            else {
                out.push(None);
                continue;
            };
            if forces.len() % 3 != 0 {
                return Err(StrucioError::parse(
                    "ase_traj",
                    format!("frame {i}"),
                    format!("forces length {} is not divisible by 3", forces.len()),
                ));
            }
            let n_eff = forces.len() / 3;
            let fixed = if exclude_fixed {
                let has_own_header = doc.contains_key("numbers.") || doc.contains_key("numbers");
                if has_own_header {
                    let c_list = parse_constraints_field(&doc)?.unwrap_or_default();
                    fixed_indices_for_constraints(&c_list, n_eff)
                } else if let Some(c_list) = parse_constraints_field(&doc)? {
                    fixed_indices_for_constraints(&c_list, n_eff)
                } else if let Some(h) = &self.header0 {
                    fixed_indices_for_constraints(&h.constraints, n_eff)
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            out.push(compute_fmax(&forces, n_eff, &fixed));
        }
        Ok(out)
    }
}

/// Streaming writer producing ASE-compatible ULM v3 `.traj` files.
pub struct AseTrajWriter {
    writer: Option<BufWriter<File>>,
    path: PathBuf,
    pos: u64,
    pos0: u64,
    offsets: Vec<i64>,
    nitems: usize,
    header_key: Option<(Vec<i32>, [bool; 3], Option<Vec<f64>>, Vec<Constraint>)>,
    multiple_headers: bool,
    finished: bool,
}

impl AseTrajWriter {
    /// Create a new ULM v3 `.traj` file for streaming writes.
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| StrucioError::io(&path, e))?;
        Self::from_file(file, path)
    }

    /// Initialize a ULM v3 `.traj` writer on an already-opened read/write `File`
    /// (such as an exclusively-created `TempAtomicFile`).
    pub fn from_file(file: File, path: PathBuf) -> Result<Self> {
        let mut writer = BufWriter::with_capacity(256 * 1024, file);

        // Write initial 48-byte ULM header + 1-slot offset table at byte 48.
        let mut hdr = [0u8; 48];
        hdr[0..8].copy_from_slice(ULM_MAGIC);
        hdr[8..24].copy_from_slice(ULM_TRAJ_TAG);
        hdr[24..32].copy_from_slice(&ULM_VERSION.to_le_bytes());
        hdr[32..40].copy_from_slice(&0i64.to_le_bytes());
        hdr[40..48].copy_from_slice(&(ULM_HEADER_BYTES as i64).to_le_bytes());
        writer.write_all(&hdr).map_err(|e| StrucioError::io(&path, e))?;
        writer
            .write_all(&(-1i64).to_le_bytes())
            .map_err(|e| StrucioError::io(&path, e))?;

        Ok(Self {
            writer: Some(writer),
            path,
            pos: ULM_HEADER_BYTES + 8,
            pos0: ULM_HEADER_BYTES,
            offsets: vec![-1],
            nitems: 0,
            header_key: None,
            multiple_headers: false,
            finished: false,
        })
    }

    fn w(&mut self) -> &mut BufWriter<File> {
        self.writer.as_mut().expect("AseTrajWriter already finished")
    }

    fn align8(&mut self) -> Result<u64> {
        let rem = self.pos % 8;
        if rem != 0 {
            let pad = 8 - rem;
            let buf = [b'#'; 8];
            let path = self.path.clone();
            self.w()
                .write_all(&buf[..pad as usize])
                .map_err(|e| StrucioError::io(&path, e))?;
            self.pos += pad;
        }
        Ok(self.pos)
    }

    fn write_array_raw(
        &mut self,
        obj: &mut Map<String, Value>,
        name: &str,
        shape: &[usize],
        dtype: &str,
        raw: &[u8],
    ) -> Result<()> {
        let off = self.align8()?;
        let path = self.path.clone();
        self.w()
            .write_all(raw)
            .map_err(|e| StrucioError::io(&path, e))?;
        self.pos += raw.len() as u64;
        insert_ndarray_meta(obj, name, shape, dtype, off);
        Ok(())
    }

    fn write_array_i32(
        &mut self,
        obj: &mut Map<String, Value>,
        name: &str,
        shape: &[usize],
        data: &[i32],
    ) -> Result<()> {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_array_raw(obj, name, shape, "int32", &raw)
    }

    fn write_array_i64(
        &mut self,
        obj: &mut Map<String, Value>,
        name: &str,
        shape: &[usize],
        data: &[i64],
    ) -> Result<()> {
        let mut raw = Vec::with_capacity(data.len() * 8);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_array_raw(obj, name, shape, "int64", &raw)
    }

    fn write_array_f32(
        &mut self,
        obj: &mut Map<String, Value>,
        name: &str,
        shape: &[usize],
        data: &[f32],
    ) -> Result<()> {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_array_raw(obj, name, shape, "float32", &raw)
    }

    fn write_array_f64(
        &mut self,
        obj: &mut Map<String, Value>,
        name: &str,
        shape: &[usize],
        data: &[f64],
    ) -> Result<()> {
        let mut raw = Vec::with_capacity(data.len() * 8);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_array_raw(obj, name, shape, "float64", &raw)
    }

    /// Append a `Frame` to the trajectory file.
    pub fn write_frame(&mut self, frame: &Frame) -> Result<()> {
        frame.validate()?;
        let mut obj = Map::new();

        let write_header = match &self.header_key {
            None => {
                obj.insert("version".to_string(), Value::from(1));
                obj.insert("ase_version".to_string(), Value::from("3.29.0"));
                self.header_key = Some((
                    frame.numbers.clone(),
                    frame.pbc,
                    frame.masses.clone(),
                    frame.constraints.clone(),
                ));
                true
            }
            Some((nums, pbc, masses, constraints)) => {
                if !self.multiple_headers
                    && (nums != &frame.numbers
                        || pbc != &frame.pbc
                        || masses != &frame.masses
                        || constraints != &frame.constraints)
                {
                    self.multiple_headers = true;
                }
                self.multiple_headers
            }
        };

        let n_atoms = frame.n_atoms();
        if write_header {
            obj.insert(
                "pbc".to_string(),
                Value::Array(frame.pbc.iter().copied().map(Value::from).collect()),
            );
            self.write_array_i32(&mut obj, "numbers", &[n_atoms], &frame.numbers)?;
            if !frame.constraints.is_empty() {
                let encoded = encode_constraints_json(&frame.constraints)?;
                obj.insert("constraints".to_string(), Value::String(encoded));
            }
            if let Some(ref masses) = frame.masses {
                self.write_array_f64(&mut obj, "masses", &[n_atoms], masses)?;
            }
        }

        self.write_array_f64(&mut obj, "positions", &[n_atoms, 3], &frame.positions)?;

        let cell_vals = frame.cell.unwrap_or([0.0; 9]);
        let cell_json = Value::Array(
            (0..3)
                .map(|r| {
                    Value::Array(
                        (0..3)
                            .map(|c| Value::from(cell_vals[r * 3 + c]))
                            .collect(),
                    )
                })
                .collect(),
        );
        obj.insert("cell".to_string(), cell_json);

        if let Some(ref tags) = frame.tags {
            self.write_array_i32(&mut obj, "tags", &[n_atoms], tags)?;
        }
        if let Some(ref velocities) = frame.velocities {
            self.write_array_f64(&mut obj, "velocities", &[n_atoms, 3], velocities)?;
        }
        if let Some(ref momenta) = frame.momenta {
            self.write_array_f64(&mut obj, "momenta", &[n_atoms, 3], momenta)?;
        }
        if let Some(ref magmoms) = frame.magmoms {
            self.write_array_f64(&mut obj, "magmoms", &[n_atoms], magmoms)?;
        }
        if let Some(ref charges) = frame.charges {
            self.write_array_f64(&mut obj, "charges", &[n_atoms], charges)?;
        }

        if frame.energy.is_some()
            || frame.free_energy.is_some()
            || frame.forces.is_some()
            || frame.stress.is_some()
        {
            let mut calc = Map::new();
            calc.insert("name".to_string(), Value::from("singlepoint"));
            if let Some(e) = frame.energy {
                calc.insert("energy".to_string(), Value::from(e));
            }
            if let Some(fe) = frame.free_energy {
                calc.insert("free_energy".to_string(), Value::from(fe));
            }
            if let Some(ref forces) = frame.forces {
                self.write_array_f64(&mut calc, "forces", &[n_atoms, 3], forces)?;
            }
            if let Some(stress) = frame.stress {
                self.write_array_f64(&mut calc, "stress", &[6], &stress)?;
            }
            obj.insert("calculator.".to_string(), Value::Object(calc));
        }

        if !frame.info.is_empty() {
            let mut info_obj = Map::new();
            for (k, v) in &frame.info {
                info_obj.insert(k.clone(), meta_to_json(v));
            }
            obj.insert("info".to_string(), Value::Object(info_obj));
        }

        if !frame.arrays.is_empty() {
            let mut arrays_obj = Map::new();
            let mut bool_names = Vec::new();
            let mut str_arrays = Map::new();
            for (name, arr) in &frame.arrays {
                let cols = arr.cols();
                let shape: Vec<usize> = if cols == 1 {
                    vec![n_atoms]
                } else {
                    vec![n_atoms, cols]
                };
                match arr {
                    ArrayData::I32 { data, .. } => {
                        self.write_array_i32(&mut arrays_obj, name, &shape, data)?;
                    }
                    ArrayData::I64 { data, .. } => {
                        self.write_array_i64(&mut arrays_obj, name, &shape, data)?;
                    }
                    ArrayData::F32 { data, .. } => {
                        self.write_array_f32(&mut arrays_obj, name, &shape, data)?;
                    }
                    ArrayData::F64 { data, .. } => {
                        self.write_array_f64(&mut arrays_obj, name, &shape, data)?;
                    }
                    ArrayData::Bool { data, .. } => {
                        bool_names.push(Value::String(name.clone()));
                        self.write_array_raw(&mut arrays_obj, name, &shape, "uint8", data)?;
                    }
                    ArrayData::Str { cols, data } => {
                        str_arrays.insert(
                            name.clone(),
                            serde_json::json!({ "cols": cols, "data": data }),
                        );
                    }
                }
            }
            if !bool_names.is_empty() {
                arrays_obj.insert(
                    "strucio_bool_arrays".to_string(),
                    Value::Array(bool_names),
                );
            }
            if !str_arrays.is_empty() {
                arrays_obj.insert(
                    "strucio_str_arrays".to_string(),
                    Value::Object(str_arrays),
                );
            }
            obj.insert("arrays.".to_string(), Value::Object(arrays_obj));
        }

        // Write JSON block: i64 LE length + UTF-8 JSON bytes.
        let json_bytes = serde_json::to_vec(&Value::Object(obj))
            .map_err(|e| StrucioError::InvalidData(format!("JSON encode failed: {e}")))?;
        let item_off = self.pos;
        let json_len = json_bytes.len() as i64;
        let path = self.path.clone();
        self.w()
            .write_all(&json_len.to_le_bytes())
            .map_err(|e| StrucioError::io(&path, e))?;
        self.w()
            .write_all(&json_bytes)
            .map_err(|e| StrucioError::io(&path, e))?;
        self.pos += 8 + json_bytes.len() as u64;

        // Grow and relocate offset table matching ASE `ulm.Writer.sync()` (`* N1 = 42`).
        if self.nitems >= self.offsets.len() {
            let new_cap = self.offsets.len().saturating_mul(ULM_N1).max(ULM_N1);
            self.offsets.resize(new_cap, 0);
            let new_pos0 = self.align8()?;
            let mut table_buf = Vec::with_capacity(new_cap * 8);
            for &o in &self.offsets {
                table_buf.extend_from_slice(&o.to_le_bytes());
            }
            let path = self.path.clone();
            self.w()
                .write_all(&table_buf)
                .map_err(|e| StrucioError::io(&path, e))?;
            self.pos += table_buf.len() as u64;
            self.pos0 = new_pos0;
        }

        self.offsets[self.nitems] = item_off as i64;
        self.nitems += 1;
        Ok(())
    }

    /// Flush buffered bytes, update header counts and offset table, and finalize the file.
    pub fn finish(mut self) -> Result<()> {
        self.commit_header()?;
        self.finished = true;
        Ok(())
    }

    /// Finalize the trajectory and return the underlying `File` handle (for atomic rename).
    pub fn finish_into_file(mut self) -> Result<File> {
        self.commit_header()?;
        self.finished = true;
        let bw = self.writer.take().expect("AseTrajWriter already finished");
        bw.into_inner()
            .map_err(|e| StrucioError::io(&self.path, e.into_error()))
    }

    fn commit_header(&mut self) -> Result<()> {
        let Some(writer) = self.writer.as_mut() else {
            return Ok(());
        };
        writer
            .flush()
            .map_err(|e| StrucioError::io(&self.path, e))?;
        let file = writer.get_mut();
        file.seek(SeekFrom::Start(32))
            .map_err(|e| StrucioError::io(&self.path, e))?;
        file.write_all(&(self.nitems as i64).to_le_bytes())
            .map_err(|e| StrucioError::io(&self.path, e))?;
        file.write_all(&(self.pos0 as i64).to_le_bytes())
            .map_err(|e| StrucioError::io(&self.path, e))?;
        if self.nitems > 0 {
            file.seek(SeekFrom::Start(self.pos0))
                .map_err(|e| StrucioError::io(&self.path, e))?;
            let mut buf = Vec::with_capacity(self.nitems * 8);
            for &o in &self.offsets[..self.nitems] {
                buf.extend_from_slice(&o.to_le_bytes());
            }
            file.write_all(&buf)
                .map_err(|e| StrucioError::io(&self.path, e))?;
        }
        file.seek(SeekFrom::End(0))
            .map_err(|e| StrucioError::io(&self.path, e))?;
        file.flush().map_err(|e| StrucioError::io(&self.path, e))?;
        Ok(())
    }
}

impl Drop for AseTrajWriter {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.commit_header();
        }
    }
}

fn read_i64_le(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(bytes.try_into().unwrap())
}

fn is_little_endian(doc: &Map<String, Value>) -> bool {
    doc.get("_little_endian")
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

fn insert_ndarray_meta(
    obj: &mut Map<String, Value>,
    name: &str,
    shape: &[usize],
    dtype: &str,
    offset: u64,
) {
    let shape_val = Value::Array(shape.iter().map(|&s| Value::from(s as u64)).collect());
    obj.insert(
        format!("{name}."),
        serde_json::json!({ "ndarray": [shape_val, dtype, offset] }),
    );
}

#[derive(Debug)]
struct ArrayMeta {
    shape: Vec<usize>,
    dtype: String,
    offset: u64,
}

fn parse_ndarray_meta(val: &Value) -> Result<ArrayMeta> {
    let arr = val
        .get("ndarray")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .ok_or_else(|| StrucioError::parse("ase_traj", "ndarray", "malformed ndarray metadata"))?;
    let shape_arr = arr[0]
        .as_array()
        .ok_or_else(|| StrucioError::parse("ase_traj", "ndarray", "invalid shape array"))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for s in shape_arr {
        let dim = s.as_u64().ok_or_else(|| {
            StrucioError::parse("ase_traj", "ndarray", "shape dimension must be non-negative int")
        })?;
        shape.push(usize::try_from(dim).map_err(|_| {
            StrucioError::parse("ase_traj", "ndarray", "shape dimension overflows usize")
        })?);
    }
    let dtype = arr[1]
        .as_str()
        .ok_or_else(|| StrucioError::parse("ase_traj", "ndarray", "invalid dtype name"))?
        .to_string();
    let offset = arr[2]
        .as_u64()
        .ok_or_else(|| StrucioError::parse("ase_traj", "ndarray", "invalid byte offset"))?;
    Ok(ArrayMeta {
        shape,
        dtype,
        offset,
    })
}

fn read_ndarray_bytes_into(
    file: &File,
    file_len: u64,
    path: &Path,
    meta: &ArrayMeta,
    elem_size: usize,
    raw: &mut Vec<u8>,
) -> Result<()> {
    let mut count: usize = 1;
    for &d in &meta.shape {
        count = count
            .checked_mul(d)
            .ok_or_else(|| StrucioError::parse("ase_traj", "ndarray", "element count overflow"))?;
    }
    let byte_len = count
        .checked_mul(elem_size)
        .ok_or_else(|| StrucioError::parse("ase_traj", "ndarray", "byte size overflow"))?;
    if byte_len > MAX_ARRAY_BYTES {
        return Err(StrucioError::parse(
            "ase_traj",
            "ndarray",
            format!("array byte size {byte_len} exceeds safety limit"),
        ));
    }
    let end = meta.offset.checked_add(byte_len as u64).ok_or_else(|| {
        StrucioError::parse("ase_traj", "ndarray", "array end offset overflow")
    })?;
    if end > file_len {
        return Err(StrucioError::parse(
            "ase_traj",
            "ndarray",
            format!("array ({}..{end}) exceeds file length {file_len}", meta.offset),
        ));
    }
    if raw.len() < byte_len {
        raw.try_reserve_exact(byte_len - raw.len())
            .map_err(|_| StrucioError::parse("ase_traj", "ndarray", "allocation failed"))?;
    }
    raw.resize(byte_len, 0);
    read_at_exact(file, meta.offset, raw).map_err(|e| StrucioError::io(path, e))?;
    Ok(())
}

fn read_ndarray_bytes(
    file: &File,
    file_len: u64,
    path: &Path,
    meta: &ArrayMeta,
    elem_size: usize,
) -> Result<Vec<u8>> {
    let mut raw = Vec::new();
    read_ndarray_bytes_into(file, file_len, path, meta, elem_size, &mut raw)?;
    Ok(raw)
}

fn compute_fmax_from_raw_f64_le(raw: &[u8], n_atoms: usize, fixed_indices: &[usize]) -> Option<f64> {
    if n_atoms == 0 || raw.len() != n_atoms.checked_mul(24)? {
        return None;
    }
    let mut max_sq = -1.0_f64;
    let mut has_movable = false;
    if fixed_indices.is_empty() {
        for ch in raw.chunks_exact(24) {
            let fx = f64::from_le_bytes(ch[0..8].try_into().unwrap());
            let fy = f64::from_le_bytes(ch[8..16].try_into().unwrap());
            let fz = f64::from_le_bytes(ch[16..24].try_into().unwrap());
            let sq = fx * fx + fy * fy + fz * fz;
            if !sq.is_finite() {
                return None;
            }
            if sq > max_sq {
                max_sq = sq;
            }
            has_movable = true;
        }
    } else {
        let mut fixed = vec![false; n_atoms];
        for &idx in fixed_indices {
            if idx < n_atoms {
                fixed[idx] = true;
            }
        }
        for (is_fixed, ch) in fixed.into_iter().zip(raw.chunks_exact(24)) {
            if is_fixed {
                continue;
            }
            let fx = f64::from_le_bytes(ch[0..8].try_into().unwrap());
            let fy = f64::from_le_bytes(ch[8..16].try_into().unwrap());
            let fz = f64::from_le_bytes(ch[16..24].try_into().unwrap());
            let sq = fx * fx + fy * fy + fz * fz;
            if !sq.is_finite() {
                return None;
            }
            if sq > max_sq {
                max_sq = sq;
            }
            has_movable = true;
        }
    }
    if !has_movable || max_sq < 0.0 {
        None
    } else {
        let out = max_sq.sqrt();
        out.is_finite().then_some(out)
    }
}

fn compute_fmax_from_raw_f32_le(raw: &[u8], n_atoms: usize, fixed_indices: &[usize]) -> Option<f64> {
    if n_atoms == 0 || raw.len() != n_atoms.checked_mul(12)? {
        return None;
    }
    let mut max_sq = -1.0_f64;
    let mut has_movable = false;
    if fixed_indices.is_empty() {
        for ch in raw.chunks_exact(12) {
            let fx = f32::from_le_bytes(ch[0..4].try_into().unwrap()) as f64;
            let fy = f32::from_le_bytes(ch[4..8].try_into().unwrap()) as f64;
            let fz = f32::from_le_bytes(ch[8..12].try_into().unwrap()) as f64;
            let sq = fx * fx + fy * fy + fz * fz;
            if !sq.is_finite() {
                return None;
            }
            if sq > max_sq {
                max_sq = sq;
            }
            has_movable = true;
        }
    } else {
        let mut fixed = vec![false; n_atoms];
        for &idx in fixed_indices {
            if idx < n_atoms {
                fixed[idx] = true;
            }
        }
        for (is_fixed, ch) in fixed.into_iter().zip(raw.chunks_exact(12)) {
            if is_fixed {
                continue;
            }
            let fx = f32::from_le_bytes(ch[0..4].try_into().unwrap()) as f64;
            let fy = f32::from_le_bytes(ch[4..8].try_into().unwrap()) as f64;
            let fz = f32::from_le_bytes(ch[8..12].try_into().unwrap()) as f64;
            let sq = fx * fx + fy * fy + fz * fz;
            if !sq.is_finite() {
                return None;
            }
            if sq > max_sq {
                max_sq = sq;
            }
            has_movable = true;
        }
    }
    if !has_movable || max_sq < 0.0 {
        None
    } else {
        let out = max_sq.sqrt();
        out.is_finite().then_some(out)
    }
}

fn read_i32_vec_from_meta(
    file: &File,
    file_len: u64,
    path: &Path,
    meta: &ArrayMeta,
    le: bool,
) -> Result<Vec<i32>> {
    match meta.dtype.as_str() {
        "int64" | "<i8" | ">i8" => {
            let raw = read_ndarray_bytes(file, file_len, path, meta, 8)?;
            let mut out = Vec::with_capacity(raw.len() / 8);
            for ch in raw.chunks_exact(8) {
                let v = if le {
                    i64::from_le_bytes(ch.try_into().unwrap())
                } else {
                    i64::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(i32::try_from(v).map_err(|_| {
                    StrucioError::parse("ase_traj", "ndarray", format!("int64 value {v} exceeds i32"))
                })?);
            }
            Ok(out)
        }
        "int32" | "<i4" | ">i4" => {
            let raw = read_ndarray_bytes(file, file_len, path, meta, 4)?;
            let mut out = Vec::with_capacity(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = if le {
                    i32::from_le_bytes(ch.try_into().unwrap())
                } else {
                    i32::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v);
            }
            Ok(out)
        }
        "int16" | "<i2" | ">i2" => {
            let raw = read_ndarray_bytes(file, file_len, path, meta, 2)?;
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let v = if le {
                    i16::from_le_bytes(ch.try_into().unwrap())
                } else {
                    i16::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v as i32);
            }
            Ok(out)
        }
        "uint8" | "int8" => {
            let raw = read_ndarray_bytes(file, file_len, path, meta, 1)?;
            Ok(if meta.dtype == "int8" {
                raw.into_iter().map(|b| (b as i8) as i32).collect()
            } else {
                raw.into_iter().map(|b| b as i32).collect()
            })
        }
        other => Err(StrucioError::parse(
            "ase_traj",
            "ndarray",
            format!("unsupported integer dtype '{other}'"),
        )),
    }
}

fn read_f64_vec_from_meta(
    file: &File,
    file_len: u64,
    path: &Path,
    meta: &ArrayMeta,
    le: bool,
) -> Result<Vec<f64>> {
    match meta.dtype.as_str() {
        "float64" | "<f8" | ">f8" => {
            let raw = read_ndarray_bytes(file, file_len, path, meta, 8)?;
            let mut out = Vec::with_capacity(raw.len() / 8);
            for ch in raw.chunks_exact(8) {
                let v = if le {
                    f64::from_le_bytes(ch.try_into().unwrap())
                } else {
                    f64::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v);
            }
            Ok(out)
        }
        "float32" | "<f4" | ">f4" => {
            let raw = read_ndarray_bytes(file, file_len, path, meta, 4)?;
            let mut out = Vec::with_capacity(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = if le {
                    f32::from_le_bytes(ch.try_into().unwrap())
                } else {
                    f32::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v as f64);
            }
            Ok(out)
        }
        other => Err(StrucioError::parse(
            "ase_traj",
            "ndarray",
            format!("unsupported float dtype '{other}'"),
        )),
    }
}

fn read_i32_field(
    file: &File,
    file_len: u64,
    path: &Path,
    doc: &Map<String, Value>,
    name: &str,
    le: bool,
    expected_len: usize,
) -> Result<Option<Vec<i32>>> {
    let dot_key = format!("{name}.");
    let vec_opt = if let Some(v) = doc.get(&dot_key) {
        let meta = parse_ndarray_meta(v)?;
        Some(read_i32_vec_from_meta(file, file_len, path, &meta, le)?)
    } else if let Some(Value::Array(arr)) = doc.get(name) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let n = item.as_i64().ok_or_else(|| {
                StrucioError::parse("ase_traj", name, "expected integer array element")
            })?;
            out.push(i32::try_from(n).map_err(|_| {
                StrucioError::parse("ase_traj", name, format!("int value {n} exceeds i32"))
            })?);
        }
        Some(out)
    } else {
        None
    };

    if let Some(ref v) = vec_opt
        && expected_len > 0
        && v.len() != expected_len
    {
        return Err(StrucioError::parse(
            "ase_traj",
            name,
            format!("length mismatch: expected {expected_len}, got {}", v.len()),
        ));
    }
    Ok(vec_opt)
}

fn read_f64_field(
    file: &File,
    file_len: u64,
    path: &Path,
    doc: &Map<String, Value>,
    name: &str,
    le: bool,
    expected_shape: Option<&[usize]>,
) -> Result<Option<Vec<f64>>> {
    let dot_key = format!("{name}.");
    let vec_opt = if let Some(v) = doc.get(&dot_key) {
        let meta = parse_ndarray_meta(v)?;
        if let Some(shape) = expected_shape
            && meta.shape.as_slice() != shape
        {
            return Err(StrucioError::parse(
                "ase_traj",
                name,
                format!("shape mismatch: expected {shape:?}, got {:?}", meta.shape),
            ));
        }
        Some(read_f64_vec_from_meta(file, file_len, path, &meta, le)?)
    } else if let Some(val) = doc.get(name) {
        if let Some(shape) = expected_shape {
            match shape {
                &[len] => {
                    let arr = val.as_array().ok_or_else(|| {
                        StrucioError::parse("ase_traj", name, "expected 1D array")
                    })?;
                    if arr.len() != len {
                        return Err(StrucioError::parse(
                            "ase_traj",
                            name,
                            format!("shape mismatch: expected [{len}], got {}", arr.len()),
                        ));
                    }
                    if arr.iter().any(|x| !x.is_number()) {
                        return Err(StrucioError::parse(
                            "ase_traj",
                            name,
                            "expected 1D array of numbers",
                        ));
                    }
                }
                &[rows, cols] => {
                    let arr = val.as_array().ok_or_else(|| {
                        StrucioError::parse("ase_traj", name, "expected 2D array")
                    })?;
                    if arr.len() != rows {
                        return Err(StrucioError::parse(
                            "ase_traj",
                            name,
                            format!("shape mismatch: expected [{rows}, {cols}], got {} rows", arr.len()),
                        ));
                    }
                    for row in arr {
                        let r = row.as_array().ok_or_else(|| {
                            StrucioError::parse("ase_traj", name, "expected 2D array row")
                        })?;
                        if r.len() != cols {
                            return Err(StrucioError::parse(
                                "ase_traj",
                                name,
                                format!("shape mismatch: expected [{rows}, {cols}], got row len {}", r.len()),
                            ));
                        }
                        if r.iter().any(|x| !x.is_number()) {
                            return Err(StrucioError::parse(
                                "ase_traj",
                                name,
                                "expected 2D array of numbers",
                            ));
                        }
                    }
                }
                _ => unreachable!("unsupported expected_shape rank"),
            }
        }
        let mut out = Vec::new();
        flatten_json_f64(val, &mut out, name)?;
        Some(out)
    } else {
        None
    };

    if let (Some(v), Some(shape)) = (&vec_opt, expected_shape) {
        let mut want = 1usize;
        for &d in shape {
            want = want.checked_mul(d).ok_or_else(|| {
                StrucioError::parse("ase_traj", name, "expected shape overflows usize")
            })?;
        }
        if v.len() != want {
            return Err(StrucioError::parse(
                "ase_traj",
                name,
                format!("length mismatch: expected {want}, got {}", v.len()),
            ));
        }
    }
    Ok(vec_opt)
}

fn flatten_json_f64(val: &Value, out: &mut Vec<f64>, field: &str) -> Result<()> {
    match val {
        Value::Number(n) => {
            let v = n.as_f64().ok_or_else(|| {
                StrucioError::parse("ase_traj", field, "non-representable float")
            })?;
            out.push(v);
            Ok(())
        }
        Value::Array(arr) => {
            for item in arr {
                flatten_json_f64(item, out, field)?;
            }
            Ok(())
        }
        _ => Err(StrucioError::parse(
            "ase_traj",
            field,
            "expected numeric value or nested array",
        )),
    }
}

fn read_cell_field(
    file: &File,
    file_len: u64,
    path: &Path,
    doc: &Map<String, Value>,
    le: bool,
) -> Result<Option<[f64; 9]>> {
    let Some(v) = read_f64_field(file, file_len, path, doc, "cell", le, None)? else {
        return Ok(None);
    };
    if v.len() != 9 {
        return Err(StrucioError::parse(
            "ase_traj",
            "cell",
            format!("expected 9 cell elements, got {}", v.len()),
        ));
    }
    let mut cell = [0.0f64; 9];
    cell.copy_from_slice(&v);
    if cell.iter().all(|&x| x == 0.0) {
        Ok(None)
    } else {
        Ok(Some(cell))
    }
}

fn read_stress_field(
    file: &File,
    file_len: u64,
    path: &Path,
    calc: &Map<String, Value>,
    le: bool,
) -> Result<Option<[f64; 6]>> {
    let Some(v) = read_f64_field(file, file_len, path, calc, "stress", le, None)? else {
        return Ok(None);
    };
    if v.len() == 6 {
        let mut s = [0.0f64; 6];
        s.copy_from_slice(&v);
        Ok(Some(s))
    } else if v.len() == 9 {
        // Convert 3x3 symmetric tensor to Voigt [xx, yy, zz, yz, xz, xy].
        Ok(Some([v[0], v[4], v[8], v[5], v[2], v[1]]))
    } else {
        Err(StrucioError::parse(
            "ase_traj",
            "calculator.stress",
            format!("expected 6 or 9 stress elements, got {}", v.len()),
        ))
    }
}

fn parse_pbc(doc: &Map<String, Value>) -> Result<[bool; 3]> {
    let Some(val) = doc.get("pbc") else {
        return Ok([false, false, false]);
    };
    match val {
        Value::Bool(b) => Ok([*b, *b, *b]),
        Value::Array(arr) if arr.len() == 3 => Ok([
            arr[0].as_bool().ok_or_else(|| {
                StrucioError::parse("ase_traj", "pbc", "pbc entries must be booleans")
            })?,
            arr[1].as_bool().ok_or_else(|| {
                StrucioError::parse("ase_traj", "pbc", "pbc entries must be booleans")
            })?,
            arr[2].as_bool().ok_or_else(|| {
                StrucioError::parse("ase_traj", "pbc", "pbc entries must be booleans")
            })?,
        ]),
        _ => Err(StrucioError::parse(
            "ase_traj",
            "pbc",
            "expected boolean or 3-element boolean array",
        )),
    }
}

fn parse_shared_header(
    file: &File,
    file_len: u64,
    path: &Path,
    doc: &Map<String, Value>,
    le: bool,
) -> Result<SharedHeader> {
    let pbc = parse_pbc(doc)?;
    let numbers = read_i32_field(file, file_len, path, doc, "numbers", le, 0)?
        .ok_or_else(|| StrucioError::parse("ase_traj", "numbers", "missing atomic numbers"))?;
    let masses = read_f64_field(
        file,
        file_len,
        path,
        doc,
        "masses",
        le,
        Some(&[numbers.len()]),
    )?;
    let constraints = parse_constraints_field(doc)?.unwrap_or_default();
    Ok(SharedHeader {
        pbc,
        numbers,
        masses,
        constraints,
    })
}

fn parse_constraints_field(doc: &Map<String, Value>) -> Result<Option<Vec<Constraint>>> {
    let Some(val) = doc.get("constraints") else {
        return Ok(None);
    };
    Ok(Some(parse_constraints_json(val, "ase_traj")?))
}

/// Parse ASE JSON-encoded constraints (`[{"name": ..., "kwargs": ...}]` or JSON string).
pub(crate) fn parse_constraints_json(val: &Value, format: &'static str) -> Result<Vec<Constraint>> {
    let arr: Vec<Value> = match val {
        Value::String(s) => serde_json::from_str(s).map_err(|e| {
            StrucioError::parse(format, "constraints", format!("invalid JSON: {e}"))
        })?,
        Value::Array(a) => a.clone(),
        _ => {
            return Err(StrucioError::parse(
                format,
                "constraints",
                "constraints field must be a JSON string or array",
            ));
        }
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let name = item.get("name").and_then(Value::as_str).unwrap_or("");
        let kwargs = item.get("kwargs").and_then(Value::as_object);
        match (name, kwargs) {
            ("FixAtoms", Some(kw)) => {
                if let Some(inds) = kw.get("indices").and_then(Value::as_array) {
                    let mut indices = Vec::with_capacity(inds.len());
                    for x in inds {
                        let idx = x.as_u64().ok_or_else(|| {
                            StrucioError::parse(format, "constraints", "invalid FixAtoms index")
                        })?;
                        indices.push(u32::try_from(idx).map_err(|_| {
                            StrucioError::parse(format, "constraints", "FixAtoms index overflows u32")
                        })?);
                    }
                    out.push(Constraint::FixAtoms { indices });
                } else {
                    out.push(Constraint::Unknown {
                        raw_json: item.to_string(),
                    });
                }
            }
            ("FixCartesian", Some(kw)) | ("FixScaled", Some(kw)) => {
                let is_scaled = name == "FixScaled";
                let mask_val = kw.get("mask").and_then(Value::as_array);
                let a_val = kw.get("a");
                if let (Some(mv), Some(av)) = (mask_val, a_val)
                    && mv.len() == 3
                    && let (Some(m0), Some(m1), Some(m2)) =
                        (mv[0].as_bool(), mv[1].as_bool(), mv[2].as_bool())
                {
                    let mask = [m0, m1, m2];
                    let indices: Vec<u64> = if let Some(arr) = av.as_array() {
                        arr.iter().filter_map(Value::as_u64).collect()
                    } else if let Some(idx) = av.as_u64() {
                        vec![idx]
                    } else {
                        Vec::new()
                    };
                    if !indices.is_empty() {
                        for idx in indices {
                            let idx_u32 = u32::try_from(idx).map_err(|_| {
                                StrucioError::parse(
                                    format,
                                    "constraints",
                                    "constraint index overflows u32",
                                )
                            })?;
                            out.push(if is_scaled {
                                Constraint::FixScaled { index: idx_u32, mask }
                            } else {
                                Constraint::FixCartesian { index: idx_u32, mask }
                            });
                        }
                        continue;
                    }
                }
                out.push(Constraint::Unknown {
                    raw_json: item.to_string(),
                });
            }
            _ => {
                out.push(Constraint::Unknown {
                    raw_json: item.to_string(),
                });
            }
        }
    }
    Ok(out)
}

fn encode_constraints_json(constraints: &[Constraint]) -> Result<String> {
    let mut items = Vec::with_capacity(constraints.len());
    for c in constraints {
        match c {
            Constraint::FixAtoms { indices } => {
                items.push(serde_json::json!({
                    "name": "FixAtoms",
                    "kwargs": { "indices": indices },
                }));
            }
            Constraint::FixCartesian { index, mask } => {
                items.push(serde_json::json!({
                    "name": "FixCartesian",
                    "kwargs": { "a": [index], "mask": mask },
                }));
            }
            Constraint::FixScaled { index, mask } => {
                items.push(serde_json::json!({
                    "name": "FixScaled",
                    "kwargs": { "a": [index], "mask": mask },
                }));
            }
            Constraint::Unknown { raw_json } => {
                let v: Value = serde_json::from_str(raw_json).map_err(|e| {
                    StrucioError::InvalidData(format!("invalid unknown constraint JSON: {e}"))
                })?;
                items.push(v);
            }
        }
    }
    serde_json::to_string(&items)
        .map_err(|e| StrucioError::InvalidData(format!("failed to encode constraints: {e}")))
}

fn read_custom_arrays(
    file: &File,
    file_len: u64,
    path: &Path,
    doc: &Map<String, Value>,
    parent_le: bool,
    n_atoms: usize,
) -> Result<BTreeMap<String, ArrayData>> {
    let mut out = BTreeMap::new();
    let Some(arrays_obj) = doc.get("arrays.").and_then(Value::as_object) else {
        return Ok(out);
    };
    let le = arrays_obj
        .get("_little_endian")
        .and_then(Value::as_bool)
        .unwrap_or(parent_le);
    let mut bool_names = std::collections::BTreeSet::new();
    if let Some(Value::Array(names)) = arrays_obj.get("strucio_bool_arrays") {
        for n in names {
            if let Some(s) = n.as_str() {
                bool_names.insert(s.to_string());
            }
        }
    }
    for (k, v) in arrays_obj {
        let Some(name) = k.strip_suffix('.') else {
            continue;
        };
        let meta = parse_ndarray_meta(v)?;
        let cols = match meta.shape.as_slice() {
            [n] if *n == n_atoms => 1usize,
            [n, c] if *n == n_atoms && *c > 0 => *c,
            _ => {
                return Err(StrucioError::parse(
                    "ase_traj",
                    format!("arrays.{name}"),
                    format!("unexpected array shape {:?} for n_atoms={n_atoms}", meta.shape),
                ));
            }
        };
        let eff_le = if meta.dtype.starts_with('<') {
            true
        } else if meta.dtype.starts_with('>') {
            false
        } else {
            le
        };
        let arr = match meta.dtype.as_str() {
            "int32" | "<i4" | ">i4" => {
                let raw = read_ndarray_bytes(file, file_len, path, &meta, 4)?;
                let mut data = Vec::with_capacity(raw.len() / 4);
                for ch in raw.chunks_exact(4) {
                    let b: [u8; 4] = ch.try_into().unwrap();
                    data.push(if eff_le { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) });
                }
                ArrayData::I32 { cols, data }
            }
            "int64" | "<i8" | ">i8" => {
                let raw = read_ndarray_bytes(file, file_len, path, &meta, 8)?;
                let mut data = Vec::with_capacity(raw.len() / 8);
                for ch in raw.chunks_exact(8) {
                    let b: [u8; 8] = ch.try_into().unwrap();
                    data.push(if eff_le { i64::from_le_bytes(b) } else { i64::from_be_bytes(b) });
                }
                ArrayData::I64 { cols, data }
            }
            "float32" | "<f4" | ">f4" => {
                let raw = read_ndarray_bytes(file, file_len, path, &meta, 4)?;
                let mut data = Vec::with_capacity(raw.len() / 4);
                for ch in raw.chunks_exact(4) {
                    let b: [u8; 4] = ch.try_into().unwrap();
                    data.push(if eff_le { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) });
                }
                ArrayData::F32 { cols, data }
            }
            "float64" | "<f8" | ">f8" => {
                let raw = read_ndarray_bytes(file, file_len, path, &meta, 8)?;
                let mut data = Vec::with_capacity(raw.len() / 8);
                for ch in raw.chunks_exact(8) {
                    let b: [u8; 8] = ch.try_into().unwrap();
                    data.push(if eff_le { f64::from_le_bytes(b) } else { f64::from_be_bytes(b) });
                }
                ArrayData::F64 { cols, data }
            }
            "uint8" | "bool" | "|u1" | "|b1" => {
                let raw = read_ndarray_bytes(file, file_len, path, &meta, 1)?;
                if bool_names.contains(name) || meta.dtype == "bool" || meta.dtype == "|b1" {
                    let data = raw.into_iter().map(|b| u8::from(b != 0)).collect();
                    ArrayData::Bool { cols, data }
                } else {
                    let data = raw.into_iter().map(i32::from).collect();
                    ArrayData::I32 { cols, data }
                }
            }
            other => {
                return Err(StrucioError::parse(
                    "ase_traj",
                    format!("arrays.{name}"),
                    format!("unsupported custom array dtype '{other}'"),
                ));
            }
        };
        out.insert(name.to_string(), arr);
    }
    if let Some(str_map) = arrays_obj.get("strucio_str_arrays").and_then(Value::as_object) {
        for (name, spec) in str_map {
            let cols = spec
                .get("cols")
                .and_then(Value::as_u64)
                .and_then(|c| usize::try_from(c).ok())
                .filter(|&c| c > 0)
                .ok_or_else(|| {
                    StrucioError::parse(
                        "ase_traj",
                        format!("arrays.{name}"),
                        "invalid string array cols",
                    )
                })?;
            let data_arr = spec
                .get("data")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    StrucioError::parse(
                        "ase_traj",
                        format!("arrays.{name}"),
                        "missing string array data",
                    )
                })?;
            let expected = n_atoms.checked_mul(cols).ok_or_else(|| {
                StrucioError::parse(
                    "ase_traj",
                    format!("arrays.{name}"),
                    "string array length overflows usize",
                )
            })?;
            if data_arr.len() != expected {
                return Err(StrucioError::parse(
                    "ase_traj",
                    format!("arrays.{name}"),
                    format!("string array length {} != {n_atoms} * {cols}", data_arr.len()),
                ));
            }
            let mut data = Vec::with_capacity(data_arr.len());
            for item in data_arr {
                let s = item.as_str().ok_or_else(|| {
                    StrucioError::parse(
                        "ase_traj",
                        format!("arrays.{name}"),
                        "expected string element in string array",
                    )
                })?;
                data.push(s.to_string());
            }
            out.insert(name.clone(), ArrayData::Str { cols, data });
        }
    }
    Ok(out)
}

fn json_to_meta(v: &Value) -> MetaValue {
    match v {
        Value::Null => MetaValue::Null,
        Value::Bool(b) => MetaValue::Bool(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                MetaValue::Int(i)
            } else {
                MetaValue::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(s) => MetaValue::String(s.clone()),
        Value::Array(arr) => {
            if !arr.is_empty() && arr.iter().all(|x| x.as_i64().is_some()) {
                MetaValue::IntVec(arr.iter().map(|x| x.as_i64().unwrap()).collect())
            } else if !arr.is_empty() && arr.iter().all(|x| x.as_f64().is_some()) {
                MetaValue::FloatVec(arr.iter().map(|x| x.as_f64().unwrap()).collect())
            } else {
                MetaValue::Json(v.clone())
            }
        }
        Value::Object(_) => MetaValue::Json(v.clone()),
    }
}

fn meta_to_json(m: &MetaValue) -> Value {
    match m {
        MetaValue::Null => Value::Null,
        MetaValue::Bool(b) => Value::Bool(*b),
        MetaValue::Int(i) => Value::from(*i),
        MetaValue::Float(f) => Value::from(*f),
        MetaValue::String(s) => Value::String(s.clone()),
        MetaValue::IntVec(v) => Value::Array(v.iter().copied().map(Value::from).collect()),
        MetaValue::FloatVec(v) => Value::Array(v.iter().copied().map(Value::from).collect()),
        MetaValue::Matrix { rows, cols, data } => {
            if rows.checked_mul(*cols) == Some(data.len()) {
                Value::Array(
                    (0..*rows)
                        .map(|r| {
                            Value::Array(
                                (0..*cols)
                                    .map(|c| Value::from(data[r * cols + c]))
                                    .collect(),
                            )
                        })
                        .collect(),
                )
            } else {
                Value::Array(data.iter().copied().map(Value::from).collect())
            }
        }
        MetaValue::Json(v) => v.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ulm_traj_roundtrip_and_fast_scalars() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.traj");

        let mut f0 = Frame::new(vec![1, 8], vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.96]).unwrap();
        f0.cell = Some([6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0]);
        f0.pbc = [true, true, true];
        f0.energy = Some(-10.25);
        f0.free_energy = Some(-10.1);
        f0.forces = Some(vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.5]);
        f0.stress = Some([1.0, 2.0, 3.0, 0.4, 0.5, 0.6]);
        f0.tags = Some(vec![0, 1]);
        f0.constraints = vec![
            Constraint::FixAtoms { indices: vec![0] },
            Constraint::FixCartesian {
                index: 1,
                mask: [true, false, true],
            },
        ];
        f0.info
            .insert("label".to_string(), MetaValue::String("opt".to_string()));
        f0.info.insert("step".to_string(), MetaValue::Int(7));

        let mut f1 = f0.clone();
        f1.positions = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.02];
        f1.energy = Some(-10.5);
        f1.forces = Some(vec![10.0, 0.0, 0.0, 0.0, 0.0, 0.25]);

        let mut w = AseTrajWriter::create(&path).unwrap();
        w.write_frame(&f0).unwrap();
        w.write_frame(&f1).unwrap();
        w.finish().unwrap();

        let r = AseTrajReader::open(&path, None).unwrap();
        assert_eq!(r.len(), 2);
        assert!(!r.report().file_incomplete);

        let g0 = r.read_frame(0).unwrap();
        assert_eq!(g0.numbers, vec![1, 8]);
        assert_eq!(g0.positions, f0.positions);
        assert_eq!(g0.cell, f0.cell);
        assert_eq!(g0.pbc, f0.pbc);
        assert_eq!(g0.energy, Some(-10.25));
        assert_eq!(g0.free_energy, Some(-10.1));
        assert_eq!(g0.stress, f0.stress);
        assert_eq!(g0.tags, Some(vec![0, 1]));
        assert_eq!(g0.constraints, f0.constraints);
        assert_eq!(
            g0.info.get("label"),
            Some(&MetaValue::String("opt".to_string()))
        );

        let g1 = r.read_frame(-1).unwrap();
        assert_eq!(g1.numbers, vec![1, 8]);
        assert_eq!(g1.energy, Some(-10.5));
        assert_eq!(g1.constraints, f0.constraints);

        assert_eq!(r.energies(None).unwrap(), vec![Some(-10.25), Some(-10.5)]);
        assert_eq!(r.free_energies(None).unwrap(), vec![Some(-10.1), Some(-10.1)]);
        // Atom 0 is fixed, so fmax must come from atom 1 (0.5 and 0.25).
        assert_eq!(r.fmax_all(true, None).unwrap(), vec![Some(0.5), Some(0.25)]);
    }

    #[test]
    fn rejects_legacy_pickle_traj_with_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.traj");
        std::fs::write(&path, b"\x80\x02}q\x00.").unwrap();
        let err = AseTrajReader::open(&path, None).err().unwrap();
        match err {
            StrucioError::UnsupportedFormat { fallback, .. } => assert_eq!(fallback, Some("ase")),
            other => panic!("expected UnsupportedFormat, got {other:?}"),
        }
    }

    #[test]
    fn relocates_offset_table_beyond_n1() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("many.traj");
        let mut w = AseTrajWriter::create(&path).unwrap();
        for i in 0..50 {
            let mut f = Frame::new(vec![1], vec![i as f64, 0.0, 0.0]).unwrap();
            f.energy = Some(-(i as f64));
            w.write_frame(&f).unwrap();
        }
        w.finish().unwrap();

        let r = AseTrajReader::open(&path, None).unwrap();
        assert_eq!(r.len(), 50);
        assert_eq!(r.read_frame(0).unwrap().positions[0], 0.0);
        assert_eq!(r.read_frame(49).unwrap().positions[0], 49.0);
        assert_eq!(r.energies(None).unwrap()[49], Some(-49.0));
    }

    #[test]
    fn fmax_all_merges_partial_masks_and_respects_own_empty_constraints() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fmax_edge.traj");
        let mut w = AseTrajWriter::create(&path).unwrap();

        // Frame 0: atom 0 fixed via two complementary partial FixCartesian masks.
        let mut f0 = Frame::new(vec![1, 8], vec![0.0; 6]).unwrap();
        f0.forces = Some(vec![10.0, 0.0, 0.0, 0.0, 0.5, 0.0]);
        f0.constraints = vec![
            Constraint::FixCartesian {
                index: 0,
                mask: [true, false, false],
            },
            Constraint::FixCartesian {
                index: 0,
                mask: [false, true, true],
            },
        ];
        w.write_frame(&f0).unwrap();

        // Frame 1: explicit own header (different atomic numbers) and EMPTY constraints.
        let mut f1 = Frame::new(vec![6, 8], vec![0.0; 6]).unwrap();
        f1.forces = Some(vec![3.0, 4.0, 0.0, 0.0, 0.5, 0.0]);
        f1.constraints = Vec::new();
        w.write_frame(&f1).unwrap();
        w.finish().unwrap();

        let r = AseTrajReader::open(&path, None).unwrap();
        let fmax = r.fmax_all(true, None).unwrap();
        assert_eq!(fmax, vec![Some(0.5), Some(5.0)]);
    }

    #[test]
    fn roundtrips_velocities_and_custom_arrays() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arrays.traj");
        let mut f = Frame::new(vec![1, 8], vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        f.masses = Some(vec![1.008, 15.999]);
        f.magmoms = Some(vec![0.0, 2.0]);
        f.charges = Some(vec![0.5, -0.5]);
        f.velocities = Some(vec![0.1, 0.2, 0.3, -0.4, 0.5, -0.6]);
        f.arrays.insert(
            "id".to_string(),
            ArrayData::I32 {
                cols: 1,
                data: vec![10, 20],
            },
        );
        f.arrays.insert(
            "big".to_string(),
            ArrayData::I64 {
                cols: 1,
                data: vec![1_000_000_000_000, -2_000_000_000_000],
            },
        );
        f.arrays.insert(
            "charge_f32".to_string(),
            ArrayData::F32 {
                cols: 1,
                data: vec![0.25, -0.25],
            },
        );
        f.arrays.insert(
            "vec_f64".to_string(),
            ArrayData::F64 {
                cols: 2,
                data: vec![1.5, 2.5, 3.5, 4.5],
            },
        );
        f.arrays.insert(
            "flag".to_string(),
            ArrayData::Bool {
                cols: 1,
                data: vec![1, 0],
            },
        );
        f.arrays.insert(
            "label".to_string(),
            ArrayData::Str {
                cols: 1,
                data: vec!["H1".to_string(), "O1".to_string()],
            },
        );

        let mut w = AseTrajWriter::create(&path).unwrap();
        w.write_frame(&f).unwrap();
        w.finish().unwrap();

        let r = AseTrajReader::open(&path, None).unwrap();
        let g = r.read_frame(0).unwrap();
        assert_eq!(g.masses, f.masses);
        assert_eq!(g.magmoms, f.magmoms);
        assert_eq!(g.charges, f.charges);
        assert_eq!(g.velocities, f.velocities);
        assert_eq!(g.arrays, f.arrays);
    }

    #[test]
    fn atomic_export_ase_traj_cleans_temp_on_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("cancelled.traj");
        let f = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        let tok = CancelToken::new();
        tok.cancel();
        let opts = crate::export::ExportOptions::new(FormatKind::AseTraj);
        let err = crate::export::export_frames_sync(&[f], &out, &opts, Some(&tok)).err().unwrap();
        assert!(matches!(err, StrucioError::Cancelled));
        assert!(!out.exists());
        let leftover: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");
    }

    #[test]
    fn rejects_invalid_velocity_shape() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad_vel.traj");
        let mut w = AseTrajWriter::create(&path).unwrap();
        let mut f = Frame::new(vec![1, 8], vec![0.0; 6]).unwrap();
        f.velocities = Some(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        w.write_frame(&f).unwrap();
        w.finish().unwrap();

        // Corrupt the JSON ndarray shape for `velocities.` from [2, 3] to [3, 2].
        let mut bytes = std::fs::read(&path).unwrap();
        let needle = b"\"velocities.\":{\"ndarray\":[[2,3]";
        let repl = b"\"velocities.\":{\"ndarray\":[[3,2]";
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("velocities ndarray metadata not found");
        bytes[pos..pos + needle.len()].copy_from_slice(repl);
        std::fs::write(&path, &bytes).unwrap();

        let r = AseTrajReader::open(&path, None).unwrap();
        let err = r.read_frame(0).err().unwrap();
        let msg = err.to_string();
        assert!(msg.contains("shape mismatch"), "unexpected error: {msg}");
    }

    #[test]
    fn read_batch_f32_matches_read_frame_and_detects_variable_topology() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("batch_fixed.traj");
        let mut w = AseTrajWriter::create(&path).unwrap();
        for i in 0..4usize {
            let off = i as f64 * 0.25;
            let mut f = Frame::new(
                vec![6, 1, 8],
                vec![
                    off, 0.1, 0.2,
                    1.0, off, 0.3,
                    0.4, 0.5, off + 1.0,
                ],
            )
            .unwrap();
            f.cell = Some([
                10.0 + off, 0.0, 0.0,
                0.0, 10.0, 0.0,
                0.0, 0.0, 10.0,
            ]);
            f.pbc = [true, true, true];
            f.tags = Some(vec![0, 1, i as i32]);
            f.constraints = vec![Constraint::FixAtoms { indices: vec![0] }];
            if i == 1 {
                f.energy = None;
                f.free_energy = Some(-12.5);
            } else {
                f.energy = Some(-10.0 - i as f64);
            }
            f.forces = Some(vec![
                100.0, 0.0, 0.0, // fixed atom 0 must be excluded from fmax
                0.0, 3.0, 4.0,   // norm = 5.0
                0.0, 0.0, i as f64,
            ]);
            w.write_frame(&f).unwrap();
        }
        w.finish().unwrap();

        let r = AseTrajReader::open(&path, None).unwrap();
        let idxs = [0, 2, 3, 1];
        let batch = r.read_batch_f32(&idxs, true).unwrap().expect("uniform batch");
        let frames: Vec<Frame> = idxs.iter().map(|&i| r.read_frame(i as i64).unwrap()).collect();
        let expected = FrameBatchF32::from_frames(&frames).unwrap();
        assert_eq!(batch, expected);
        assert_eq!(batch.energy[3], -12.5);
        assert_eq!(batch.fmax[0], 5.0);
        assert_eq!(batch.fmax[1], 5.0);
        assert!(r.read_batch_f32(&[], true).unwrap().is_none());

        // Variable topology must return Ok(None) so callers fall back to variable-atoms-v1.
        let vpath = dir.path().join("batch_var.traj");
        let mut vw = AseTrajWriter::create(&vpath).unwrap();
        vw.write_frame(&Frame::new(vec![1, 8], vec![0.0; 6]).unwrap()).unwrap();
        vw.write_frame(&Frame::new(vec![6, 1, 8], vec![0.0; 9]).unwrap()).unwrap();
        vw.finish().unwrap();
        let vr = AseTrajReader::open(&vpath, None).unwrap();
        assert!(vr.read_batch_f32(&[0, 1], true).unwrap().is_none());
    }
}
