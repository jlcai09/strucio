//! Read-only ASE SQLite database (`.db`) reader (schema versions 1–9).
//!
//! Opens databases strictly read-only (`SQLITE_OPEN_READ_ONLY`) using bundled `rusqlite`.
//! Maps `systems` rows into `Frame` objects including `numbers`, `positions`, `cell`,
//! `pbc`, `masses`, `tags`, `momenta`, `constraints`, `energy`, `free_energy`, `forces`,
//! `stress`, `magmoms`, `charges`, `key_value_pairs`, and JSON `data` keys.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use crate::error::{Result, StrucioError};
use crate::formats::ase_traj::parse_constraints_json;
use crate::model::{FormatKind, Frame, MetaValue};

/// Read-only indexed reader for ASE SQLite `.db` files.
pub struct AseDbReader {
    path: PathBuf,
    conn: Mutex<Connection>,
    ids: Vec<i64>,
    columns: HashSet<String>,
    version: i64,
}

impl std::fmt::Debug for AseDbReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AseDbReader")
            .field("path", &self.path)
            .field("len", &self.ids.len())
            .field("version", &self.version)
            .finish()
    }
}

fn decode_f64_blob(blob: &[u8], expected_len: usize, field: &str) -> Result<Vec<f64>> {
    if blob.len() == expected_len * 8 {
        let mut out = Vec::with_capacity(expected_len);
        for ch in blob.chunks_exact(8) {
            out.push(f64::from_le_bytes(ch.try_into().unwrap()));
        }
        return Ok(out);
    }
    if blob.len() == expected_len * 4 {
        let mut out = Vec::with_capacity(expected_len);
        for ch in blob.chunks_exact(4) {
            out.push(f32::from_le_bytes(ch.try_into().unwrap()) as f64);
        }
        return Ok(out);
    }
    Err(StrucioError::parse(
        "ase_db",
        field,
        format!(
            "unexpected float blob size {} bytes for {} elements",
            blob.len(),
            expected_len
        ),
    ))
}

fn decode_i32_blob(blob: &[u8], field: &str) -> Result<Vec<i32>> {
    if !blob.len().is_multiple_of(4) {
        return Err(StrucioError::parse(
            "ase_db",
            field,
            format!("invalid integer blob size {} bytes", blob.len()),
        ));
    }
    let mut out = Vec::with_capacity(blob.len() / 4);
    for ch in blob.chunks_exact(4) {
        out.push(i32::from_le_bytes(ch.try_into().unwrap()));
    }
    Ok(out)
}

fn decode_pbc_bits(bits: i64) -> [bool; 3] {
    [(bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0]
}

fn json_to_meta(v: &Value) -> Option<MetaValue> {
    match v {
        Value::Bool(b) => Some(MetaValue::Bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(MetaValue::Int(i))
            } else {
                n.as_f64().filter(|x| x.is_finite()).map(MetaValue::Float)
            }
        }
        Value::String(s) => Some(MetaValue::String(s.clone())),
        Value::Array(arr) if !arr.is_empty() => {
            if arr.iter().all(Value::is_i64) {
                Some(MetaValue::IntVec(
                    arr.iter().filter_map(Value::as_i64).collect(),
                ))
            } else if arr.iter().all(|x| x.as_f64().is_some_and(f64::is_finite)) {
                Some(MetaValue::FloatVec(
                    arr.iter().filter_map(Value::as_f64).collect(),
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn decode_data_blob(blob: &[u8], version: i64) -> Option<serde_json::Map<String, Value>> {
    if blob.is_empty() {
        return None;
    }
    // ASE SQLite schema v9+ (bytes_to_object) stores an 8-byte little-endian offset prefix
    // pointing to the start of the UTF-8 JSON tail; raw binary arrays live in blob[8..offset].
    let json_slice = if version >= 9 && blob.len() >= 8 {
        let offset = i64::from_le_bytes(blob[..8].try_into().ok()?);
        if offset >= 8 && (offset as usize) <= blob.len() {
            &blob[offset as usize..]
        } else {
            // Try direct JSON if offset header wasn't present
            blob
        }
    } else {
        blob
    };
    let s = std::str::from_utf8(json_slice).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    val.as_object().cloned()
}

impl AseDbReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let conn = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| StrucioError::parse("ase_db", path.display().to_string(), format!("SQLite open failed: {e}")))?;

        let version: i64 = conn
            .query_row(
                "SELECT value FROM information WHERE name = 'version' LIMIT 1",
                [],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(1);

        let mut stmt = conn
            .prepare("PRAGMA table_info(systems)")
            .map_err(|e| StrucioError::parse("ase_db", "systems", format!("not an ASE database: {e}")))?;
        let mut columns = HashSet::new();
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(1))
            .map_err(|e| StrucioError::parse("ase_db", "systems", format!("schema query failed: {e}")))?;
        for col in rows {
            columns.insert(col.map_err(|e| StrucioError::parse("ase_db", "systems", e.to_string()))?);
        }
        drop(stmt);

        if !columns.contains("id") || !columns.contains("numbers") || !columns.contains("positions") {
            return Err(StrucioError::parse(
                "ase_db",
                "systems",
                "SQLite table 'systems' missing required ASE columns",
            ));
        }

        let mut id_stmt = conn
            .prepare("SELECT id FROM systems ORDER BY id ASC")
            .map_err(|e| StrucioError::parse("ase_db", "systems", e.to_string()))?;
        let id_rows = id_stmt
            .query_map([], |r| r.get::<_, i64>(0))
            .map_err(|e| StrucioError::parse("ase_db", "systems", e.to_string()))?;
        let mut ids = Vec::new();
        for row in id_rows {
            ids.push(row.map_err(|e| StrucioError::parse("ase_db", "systems", e.to_string()))?);
        }
        drop(id_stmt);

        Ok(Self {
            path,
            conn: Mutex::new(conn),
            ids,
            columns,
            version,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::AseDb
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn schema_version(&self) -> i64 {
        self.version
    }

    pub fn row_id(&self, index: usize) -> Option<i64> {
        self.ids.get(index).copied()
    }

    pub fn read_frame(&self, index: usize) -> Result<Frame> {
        let row_id = *self.ids.get(index).ok_or(StrucioError::IndexOutOfBounds {
            index: index as i64,
            len: self.ids.len(),
        })?;
        let opt_col = |name: &str| -> String {
            if self.columns.contains(name) {
                name.to_string()
            } else {
                "NULL".to_string()
            }
        };
        let sql = format!(
            "SELECT numbers, positions, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {} FROM systems WHERE id = ?1",
            opt_col("cell"),
            opt_col("pbc"),
            opt_col("masses"),
            opt_col("tags"),
            opt_col("momenta"),
            opt_col("constraints"),
            opt_col("energy"),
            opt_col("free_energy"),
            opt_col("forces"),
            opt_col("stress"),
            opt_col("magmoms"),
            opt_col("charges"),
            opt_col("initial_magmoms"),
            opt_col("key_value_pairs"),
            opt_col("data"),
        );

        let conn = self
            .conn
            .lock()
            .map_err(|_| StrucioError::parse("ase_db", "lock", "database mutex poisoned"))?;
        let mut stmt = conn
            .prepare_cached(&sql)
            .map_err(|e| StrucioError::parse("ase_db", format!("id={row_id}"), e.to_string()))?;

        let frame = stmt
            .query_row([row_id], |row| {
                let numbers_blob: Vec<u8> = row.get(0)?;
                let positions_blob: Vec<u8> = row.get(1)?;
                let cell_blob: Option<Vec<u8>> = row.get(2)?;
                let pbc_bits: Option<i64> = row.get(3)?;
                let masses_blob: Option<Vec<u8>> = row.get(4)?;
                let tags_blob: Option<Vec<u8>> = row.get(5)?;
                let momenta_blob: Option<Vec<u8>> = row.get(6)?;
                let constraints_str: Option<String> = row.get(7)?;
                let energy: Option<f64> = row.get(8)?;
                let free_energy: Option<f64> = row.get(9)?;
                let forces_blob: Option<Vec<u8>> = row.get(10)?;
                let stress_blob: Option<Vec<u8>> = row.get(11)?;
                let magmoms_blob: Option<Vec<u8>> = row.get(12)?;
                let charges_blob: Option<Vec<u8>> = row.get(13)?;
                let init_magmoms_blob: Option<Vec<u8>> = row.get(14)?;
                let kvp_str: Option<String> = row.get(15)?;
                let data_blob: Option<Vec<u8>> = row.get(16)?;
                Ok((
                    numbers_blob,
                    positions_blob,
                    cell_blob,
                    pbc_bits,
                    masses_blob,
                    tags_blob,
                    momenta_blob,
                    constraints_str,
                    energy,
                    free_energy,
                    forces_blob,
                    stress_blob,
                    magmoms_blob,
                    charges_blob,
                    init_magmoms_blob,
                    kvp_str,
                    data_blob,
                ))
            })
            .map_err(|e| StrucioError::parse("ase_db", format!("id={row_id}"), e.to_string()))?;

        let (
            numbers_blob,
            positions_blob,
            cell_blob,
            pbc_bits,
            masses_blob,
            tags_blob,
            momenta_blob,
            constraints_str,
            energy,
            free_energy,
            forces_blob,
            stress_blob,
            magmoms_blob,
            charges_blob,
            init_magmoms_blob,
            kvp_str,
            data_blob,
        ) = frame;

        let numbers = decode_i32_blob(&numbers_blob, "numbers")?;
        let n = numbers.len();
        let positions = decode_f64_blob(&positions_blob, n * 3, "positions")?;
        let mut out = Frame::new(numbers, positions)?;

        if let Some(cb) = cell_blob
            && !cb.is_empty()
        {
            let vals = decode_f64_blob(&cb, 9, "cell")?;
            let mut c = [0.0_f64; 9];
            c.copy_from_slice(&vals);
            if c.iter().any(|&v| v != 0.0) {
                out.cell = Some(c);
            }
        }
        if let Some(bits) = pbc_bits {
            out.pbc = decode_pbc_bits(bits);
        } else {
            out.pbc = [out.cell.is_some(); 3];
        }
        if let Some(mb) = masses_blob
            && !mb.is_empty()
        {
            out.masses = Some(decode_f64_blob(&mb, n, "masses")?);
        }
        if let Some(tb) = tags_blob
            && !tb.is_empty()
        {
            out.tags = Some(decode_i32_blob(&tb, "tags")?);
        }
        if let Some(mmb) = momenta_blob
            && !mmb.is_empty()
        {
            out.momenta = Some(decode_f64_blob(&mmb, n * 3, "momenta")?);
        }
        if let Some(cs) = constraints_str
            && !cs.trim().is_empty()
            && cs.trim() != "[]"
        {
            let val: Value = serde_json::from_str(&cs).map_err(|e| {
                StrucioError::parse("ase_db", "constraints", format!("invalid JSON: {e}"))
            })?;
            out.constraints = parse_constraints_json(&val, "ase_db")?;
        }
        out.energy = energy.filter(|v| v.is_finite());
        out.free_energy = free_energy.filter(|v| v.is_finite());
        if let Some(fb) = forces_blob
            && !fb.is_empty()
        {
            out.forces = Some(decode_f64_blob(&fb, n * 3, "forces")?);
        }
        if let Some(sb) = stress_blob
            && !sb.is_empty()
        {
            let vals = decode_f64_blob(&sb, 6, "stress")?;
            let mut s = [0.0_f64; 6];
            s.copy_from_slice(&vals);
            out.stress = Some(s);
        }
        if let Some(mgb) = magmoms_blob.or(init_magmoms_blob)
            && !mgb.is_empty()
        {
            out.magmoms = Some(decode_f64_blob(&mgb, n, "magmoms")?);
        }
        if let Some(chb) = charges_blob
            && !chb.is_empty()
        {
            out.charges = Some(decode_f64_blob(&chb, n, "charges")?);
        }
        out.info
            .insert("ase_db_id".to_string(), MetaValue::Int(row_id));
        if let Some(ks) = kvp_str
            && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&ks)
        {
            for (k, v) in map {
                if let Some(mv) = json_to_meta(&v) {
                    out.info.insert(k, mv);
                }
            }
        }
        if let Some(db) = data_blob
            && let Some(map) = decode_data_blob(&db, self.version)
        {
            for (k, v) in map {
                if let Some(mv) = json_to_meta(&v) {
                    out.info.entry(k).or_insert(mv);
                }
            }
        }
        out.validate()?;
        Ok(out)
    }

    pub fn read_frames(&self) -> Result<Vec<Frame>> {
        (0..self.ids.len()).map(|i| self.read_frame(i)).collect()
    }

    pub fn energies(&self) -> Result<Vec<Option<f64>>> {
        if !self.columns.contains("energy") {
            return Ok(vec![None; self.ids.len()]);
        }
        let conn = self
            .conn
            .lock()
            .map_err(|_| StrucioError::parse("ase_db", "lock", "database mutex poisoned"))?;
        let mut stmt = conn
            .prepare("SELECT energy FROM systems ORDER BY id ASC")
            .map_err(|e| StrucioError::parse("ase_db", "energy", e.to_string()))?;
        let rows = stmt
            .query_map([], |r| r.get::<_, Option<f64>>(0))
            .map_err(|e| StrucioError::parse("ase_db", "energy", e.to_string()))?;
        let mut out = Vec::with_capacity(self.ids.len());
        for r in rows {
            out.push(r.map_err(|e| StrucioError::parse("ase_db", "energy", e.to_string()))?);
        }
        Ok(out)
    }
}
