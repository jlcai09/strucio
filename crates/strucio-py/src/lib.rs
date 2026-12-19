//! PyO3 + NumPy Python bindings for `strucio` (`abi3-py311`, no embedded tokio runtime).
//!
//! All file I/O, parsing, batch extraction, and async job waiting release the Python GIL
//! via `py.allow_threads`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods, ToPyArray,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use strucio_async::{
    AsyncWriter as RustAsyncWriter, BackpressurePolicy, CancelHandle,
    ExportJob as RustExportJob, PushError,
};
use strucio_core::formats::poscar;
use strucio_core::{
    ArrayData, AseTrajReader, CancelToken as RustCancelToken, Compression, Constraint,
    ExportOptions, ExtXyzReader, FormatKind, Frame as RustFrame, FrameBatchF32, FrameSelection,
    MetaValue, StrucioError as RustError, detect_format as rust_detect_format,
    is_legacy_pickle_traj,
};
use strucio_wire::{
    Cwb1Meta, PositionCodec, StreamRecord, decode_cwb1 as rust_decode_cwb1,
    decode_cws_stream as rust_decode_cws_stream, encode_cwb1 as rust_encode_cwb1,
    encode_cws_chunk as rust_encode_cws_chunk, encode_cws_done as rust_encode_cws_done,
    encode_cws_error as rust_encode_cws_error, encode_cws_header as rust_encode_cws_header,
};

create_exception!(_strucio, StrucioError, PyException);
create_exception!(_strucio, StrucioParseError, StrucioError);
create_exception!(_strucio, StrucioUnsupportedError, StrucioError);
create_exception!(_strucio, StrucioCancelledError, StrucioError);
create_exception!(_strucio, StrucioIoError, StrucioError);

fn to_py_err_ref(py: Python<'_>, err: &RustError) -> PyErr {
    let msg = err.to_string();
    match err {
        RustError::Parse { .. } => StrucioParseError::new_err(msg),
        RustError::UnsupportedFormat { fallback, .. } => {
            let py_err = StrucioUnsupportedError::new_err(msg);
            if let Ok(val) = py_err.value(py).as_any().setattr("fallback", *fallback) {
                let _ = val;
            }
            py_err
        }
        RustError::Cancelled => StrucioCancelledError::new_err(msg),
        RustError::Io { .. } => StrucioIoError::new_err(msg),
        RustError::IndexOutOfBounds { .. } => PyIndexError::new_err(msg),
        _ => StrucioError::new_err(msg),
    }
}

fn to_py_err(py: Python<'_>, err: RustError) -> PyErr {
    to_py_err_ref(py, &err)
}

fn parse_compression(spec: &str, zstd_level: i32) -> PyResult<Compression> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "none" | "raw" | "" => Ok(Compression::None),
        "gzip" | "gz" => Ok(Compression::Gzip),
        "zstd" | "zst" => Ok(Compression::Zstd(zstd_level)),
        other => Err(PyValueError::new_err(format!(
            "unknown compression '{other}' (expected none, gzip, or zstd)"
        ))),
    }
}

fn parse_selection(spec: &str) -> PyResult<FrameSelection> {
    let s = spec.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("all") || s == ":" {
        return Ok(FrameSelection::All);
    }
    if s.contains(',') {
        let mut out = Vec::new();
        for tok in s.split(',') {
            let v = tok
                .trim()
                .parse::<i64>()
                .map_err(|_| PyValueError::new_err(format!("invalid frame index '{tok}'")))?;
            out.push(v);
        }
        return Ok(FrameSelection::Indices(out));
    }
    if s.contains(':') {
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() > 3 {
            return Err(PyValueError::new_err(format!("invalid slice syntax '{s}'")));
        }
        let parse_opt = |p: &str| -> PyResult<Option<i64>> {
            let t = p.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<i64>()
                    .map(Some)
                    .map_err(|_| PyValueError::new_err(format!("invalid slice value '{t}'")))
            }
        };
        let start = parse_opt(parts[0])?;
        let stop = parse_opt(parts[1])?;
        let step = if parts.len() == 3 {
            parse_opt(parts[2])?.unwrap_or(1)
        } else {
            1
        };
        if step == 0 {
            return Err(PyValueError::new_err("slice step cannot be 0"));
        }
        return Ok(FrameSelection::Range { start, stop, step });
    }
    let idx = s
        .parse::<i64>()
        .map_err(|_| PyValueError::new_err(format!("invalid frame selection '{s}'")))?;
    Ok(FrameSelection::Single(idx))
}

fn resolve_out_format(output: &Path, explicit: Option<&str>) -> PyResult<FormatKind> {
    if let Some(name) = explicit {
        return FormatKind::parse_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown output format '{name}'")));
    }
    rust_detect_format(output).ok_or_else(|| {
        PyValueError::new_err(format!(
            "cannot infer output format from '{}' — pass format=...",
            output.display()
        ))
    })
}

fn meta_to_py(py: Python<'_>, val: &MetaValue) -> PyResult<Py<PyAny>> {
    match val {
        MetaValue::Null => Ok(py.None()),
        MetaValue::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
        MetaValue::Int(i) => Ok(PyInt::new(py, *i).into_any().unbind()),
        MetaValue::Float(f) => Ok(PyFloat::new(py, *f).into_any().unbind()),
        MetaValue::String(s) => Ok(PyString::new(py, s).into_any().unbind()),
        MetaValue::IntVec(v) => Ok(v.to_pyarray(py).into_any().unbind()),
        MetaValue::FloatVec(v) => Ok(v.to_pyarray(py).into_any().unbind()),
        MetaValue::Matrix { rows, cols, data } => {
            let arr = PyArray1::from_slice(py, data)
                .reshape([*rows, *cols])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            Ok(arr.into_any().unbind())
        }
        MetaValue::Json(v) => {
            let s = serde_json::to_string(v).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            let py_json = py.import("json")?;
            Ok(py_json.call_method1("loads", (s,))?.unbind())
        }
    }
}

fn py_to_meta(obj: &Bound<'_, PyAny>) -> PyResult<MetaValue> {
    if obj.is_none() {
        return Ok(MetaValue::Null);
    }
    if let Ok(b) = obj.downcast::<PyBool>() {
        return Ok(MetaValue::Bool(b.is_true()));
    }
    if let Ok(i) = obj.downcast::<PyInt>() {
        return Ok(MetaValue::Int(i.extract::<i64>()?));
    }
    if let Ok(f) = obj.downcast::<PyFloat>() {
        return Ok(MetaValue::Float(f.extract::<f64>()?));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(MetaValue::String(s.to_str()?.to_string()));
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr2.shape();
        let data: Vec<f64> = arr2.as_array().iter().copied().collect();
        return Ok(MetaValue::Matrix {
            rows: shape[0],
            cols: shape[1],
            data,
        });
    }
    if let Ok(arr1i) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(MetaValue::IntVec(arr1i.as_array().iter().copied().collect()));
    }
    if let Ok(arr1f) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(MetaValue::FloatVec(
            arr1f.as_array().iter().copied().collect(),
        ));
    }
    if let Ok(seq) = obj.downcast::<PyList>() {
        if seq.is_empty() {
            return Ok(MetaValue::FloatVec(Vec::new()));
        }
        let first = seq.get_item(0)?;
        if first.is_instance_of::<PyInt>() && !first.is_instance_of::<PyBool>() {
            let mut out = Vec::with_capacity(seq.len());
            for item in seq.iter() {
                out.push(item.extract::<i64>()?);
            }
            return Ok(MetaValue::IntVec(out));
        }
        if first.is_instance_of::<PyFloat>() {
            let mut out = Vec::with_capacity(seq.len());
            for item in seq.iter() {
                out.push(item.extract::<f64>()?);
            }
            return Ok(MetaValue::FloatVec(out));
        }
    }
    let s = obj.str()?.to_str()?.to_string();
    Ok(MetaValue::String(s))
}

fn constraint_to_py(py: Python<'_>, c: &Constraint) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    match c {
        Constraint::FixAtoms { indices } => {
            d.set_item("name", "FixAtoms")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("indices", indices)?;
            d.set_item("kwargs", kwargs)?;
        }
        Constraint::FixCartesian { index, mask } => {
            d.set_item("name", "FixCartesian")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("a", *index)?;
            kwargs.set_item("mask", mask.to_vec())?;
            d.set_item("kwargs", kwargs)?;
        }
        Constraint::FixScaled { index, mask } => {
            d.set_item("name", "FixScaled")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("a", *index)?;
            kwargs.set_item("mask", mask.to_vec())?;
            d.set_item("kwargs", kwargs)?;
        }
        Constraint::Unknown { raw_json } => {
            d.set_item("name", "Unknown")?;
            d.set_item("raw_json", raw_json)?;
        }
    }
    Ok(d.into_any().unbind())
}

fn array_data_to_py(py: Python<'_>, data: &ArrayData) -> PyResult<Py<PyAny>> {
    match data {
        ArrayData::I32 { cols, data: values } => {
            let a = PyArray1::from_slice(py, values);
            if *cols == 1 {
                Ok(a.into_any().unbind())
            } else {
                let rows = values.len() / cols;
                Ok(a.reshape([rows, *cols])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any().unbind())
            }
        }
        ArrayData::I64 { cols, data: values } => {
            let a = PyArray1::from_slice(py, values);
            if *cols == 1 {
                Ok(a.into_any().unbind())
            } else {
                let rows = values.len() / cols;
                Ok(a.reshape([rows, *cols])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any().unbind())
            }
        }
        ArrayData::F32 { cols, data: values } => {
            let a = PyArray1::from_slice(py, values);
            if *cols == 1 {
                Ok(a.into_any().unbind())
            } else {
                let rows = values.len() / cols;
                Ok(a.reshape([rows, *cols])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any().unbind())
            }
        }
        ArrayData::F64 { cols, data: values } => {
            let a = PyArray1::from_slice(py, values);
            if *cols == 1 {
                Ok(a.into_any().unbind())
            } else {
                let rows = values.len() / cols;
                Ok(a.reshape([rows, *cols])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any().unbind())
            }
        }
        ArrayData::Bool { cols, data: values } => {
            let a = PyArray1::from_iter(py, values.iter().map(|&b| b != 0));
            if *cols == 1 {
                Ok(a.into_any().unbind())
            } else {
                let rows = values.len() / cols;
                Ok(a.reshape([rows, *cols])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any().unbind())
            }
        }
        ArrayData::Str { cols, data: values } => {
            if *cols == 1 {
                Ok(PyList::new(py, values)?.into_any().unbind())
            } else {
                let rows = values.len() / cols;
                let outer = PyList::empty(py);
                for r in 0..rows {
                    let row = PyList::new(py, &values[r * cols..(r + 1) * cols])?;
                    outer.append(row)?;
                }
                Ok(outer.into_any().unbind())
            }
        }
    }
}

fn export_result_to_py(py: Python<'_>, res: strucio_async::ExportResult) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("output_path", res.output_path.to_string_lossy().as_ref())?;
    d.set_item("frames_written", res.frames_written)?;
    d.set_item("bytes_written", res.bytes_written)?;
    d.set_item("elapsed_ms", res.elapsed.as_secs_f64() * 1000.0)?;
    Ok(d.unbind())
}

#[pyclass(name = "CancelToken")]
#[derive(Clone)]
struct PyCancelToken {
    inner: Arc<RustCancelToken>,
}

#[pymethods]
impl PyCancelToken {
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(RustCancelToken::new()),
        }
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

#[pyclass(name = "Frame")]
#[derive(Clone)]
struct PyFrame {
    inner: RustFrame,
}

fn py_to_array_data(obj: &Bound<'_, PyAny>, n_atoms: usize) -> PyResult<ArrayData> {
    let check_rows = |shape: &[usize], name: &str| -> PyResult<usize> {
        if shape.is_empty() || shape.len() > 2 {
            return Err(PyValueError::new_err(format!(
                "array '{name}' must be 1D or 2D"
            )));
        }
        if shape[0] != n_atoms {
            return Err(PyValueError::new_err(format!(
                "array '{name}' first dimension {} != n_atoms ({n_atoms})",
                shape[0]
            )));
        }
        let cols = if shape.len() == 2 { shape[1] } else { 1 };
        if cols == 0 {
            return Err(PyValueError::new_err(format!(
                "array '{name}' cols must be >= 1"
            )));
        }
        Ok(cols)
    };

    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        let cols = check_rows(a.shape(), "bool")?;
        return Ok(ArrayData::Bool {
            cols,
            data: a.as_array().iter().map(|&b| u8::from(b)).collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, bool>>() {
        let cols = check_rows(a.shape(), "bool")?;
        return Ok(ArrayData::Bool {
            cols,
            data: a.as_array().iter().map(|&b| u8::from(b)).collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let cols = check_rows(a.shape(), "i32")?;
        return Ok(ArrayData::I32 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let cols = check_rows(a.shape(), "i32")?;
        return Ok(ArrayData::I32 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let cols = check_rows(a.shape(), "i64")?;
        return Ok(ArrayData::I64 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let cols = check_rows(a.shape(), "i64")?;
        return Ok(ArrayData::I64 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let cols = check_rows(a.shape(), "f32")?;
        return Ok(ArrayData::F32 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let cols = check_rows(a.shape(), "f32")?;
        return Ok(ArrayData::F32 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let cols = check_rows(a.shape(), "f64")?;
        return Ok(ArrayData::F64 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let cols = check_rows(a.shape(), "f64")?;
        return Ok(ArrayData::F64 {
            cols,
            data: a.as_array().iter().copied().collect(),
        });
    }
    if let Ok(seq) = obj.downcast::<PyList>() {
        if seq.len() != n_atoms {
            return Err(PyValueError::new_err(format!(
                "string array length {} != n_atoms ({n_atoms})",
                seq.len()
            )));
        }
        if seq.is_empty() {
            return Ok(ArrayData::Str {
                cols: 1,
                data: Vec::new(),
            });
        }
        let first = seq.get_item(0)?;
        if first.is_instance_of::<PyList>() {
            let first_row = first.downcast::<PyList>()?;
            let cols = first_row.len();
            if cols == 0 {
                return Err(PyValueError::new_err("string array cols must be >= 1"));
            }
            let mut data = Vec::with_capacity(n_atoms * cols);
            for item in seq.iter() {
                let row = item.downcast::<PyList>()?;
                if row.len() != cols {
                    return Err(PyValueError::new_err("ragged 2D string array"));
                }
                for cell in row.iter() {
                    data.push(cell.extract::<String>()?);
                }
            }
            return Ok(ArrayData::Str { cols, data });
        }
        let mut data = Vec::with_capacity(n_atoms);
        for item in seq.iter() {
            data.push(item.extract::<String>()?);
        }
        return Ok(ArrayData::Str { cols: 1, data });
    }
    if obj.hasattr("dtype")? && obj.hasattr("tolist")? {
        let kind: String = obj.getattr("dtype")?.getattr("kind")?.extract()?;
        if kind == "U" || kind == "S" {
            let py_list = obj.call_method0("tolist")?;
            return py_to_array_data(&py_list, n_atoms);
        }
    }
    Err(PyValueError::new_err(
        "unsupported Frame array dtype (expected bool/i32/i64/f32/f64 ndarray or str list)",
    ))
}

fn py_to_constraints(obj: &Bound<'_, PyList>) -> PyResult<Vec<Constraint>> {
    let mut out = Vec::with_capacity(obj.len());
    for item in obj.iter() {
        let d = item.downcast::<PyDict>()?;
        let name: String = d
            .get_item("name")?
            .ok_or_else(|| PyValueError::new_err("constraint dict missing 'name'"))?
            .extract()?;
        let kwargs = d.get_item("kwargs")?;
        match name.as_str() {
            "FixAtoms" => {
                let kw = kwargs
                    .ok_or_else(|| PyValueError::new_err("FixAtoms missing 'kwargs'"))?
                    .downcast_into::<PyDict>()?;
                let indices: Vec<u32> = kw
                    .get_item("indices")?
                    .ok_or_else(|| PyValueError::new_err("FixAtoms missing 'indices'"))?
                    .extract()?;
                out.push(Constraint::FixAtoms { indices });
            }
            "FixCartesian" => {
                let kw = kwargs
                    .ok_or_else(|| PyValueError::new_err("FixCartesian missing 'kwargs'"))?
                    .downcast_into::<PyDict>()?;
                let index: u32 = kw
                    .get_item("a")?
                    .ok_or_else(|| PyValueError::new_err("FixCartesian missing 'a'"))?
                    .extract()?;
                let mask_vec: Vec<bool> = kw
                    .get_item("mask")?
                    .ok_or_else(|| PyValueError::new_err("FixCartesian missing 'mask'"))?
                    .extract()?;
                if mask_vec.len() != 3 {
                    return Err(PyValueError::new_err("FixCartesian mask must have length 3"));
                }
                out.push(Constraint::FixCartesian {
                    index,
                    mask: [mask_vec[0], mask_vec[1], mask_vec[2]],
                });
            }
            "FixScaled" => {
                let kw = kwargs
                    .ok_or_else(|| PyValueError::new_err("FixScaled missing 'kwargs'"))?
                    .downcast_into::<PyDict>()?;
                let index: u32 = kw
                    .get_item("a")?
                    .ok_or_else(|| PyValueError::new_err("FixScaled missing 'a'"))?
                    .extract()?;
                let mask_vec: Vec<bool> = kw
                    .get_item("mask")?
                    .ok_or_else(|| PyValueError::new_err("FixScaled missing 'mask'"))?
                    .extract()?;
                if mask_vec.len() != 3 {
                    return Err(PyValueError::new_err("FixScaled mask must have length 3"));
                }
                out.push(Constraint::FixScaled {
                    index,
                    mask: [mask_vec[0], mask_vec[1], mask_vec[2]],
                });
            }
            "Unknown" => {
                let raw_json: String = d
                    .get_item("raw_json")?
                    .ok_or_else(|| PyValueError::new_err("Unknown constraint missing 'raw_json'"))?
                    .extract()?;
                out.push(Constraint::Unknown { raw_json });
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported constraint name '{other}'"
                )));
            }
        }
    }
    Ok(out)
}

#[pymethods]
impl PyFrame {
    #[new]
    #[pyo3(signature = (
        numbers,
        positions,
        *,
        cell = None,
        pbc = (false, false, false),
        energy = None,
        free_energy = None,
        forces = None,
        stress = None,
        velocities = None,
        momenta = None,
        masses = None,
        magmoms = None,
        charges = None,
        tags = None,
        fixed_indices = None,
        constraints = None,
        info = None,
        arrays = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        numbers: PyReadonlyArray1<'_, i32>,
        positions: PyReadonlyArray2<'_, f64>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: (bool, bool, bool),
        energy: Option<f64>,
        free_energy: Option<f64>,
        forces: Option<PyReadonlyArray2<'_, f64>>,
        stress: Option<PyReadonlyArray1<'_, f64>>,
        velocities: Option<PyReadonlyArray2<'_, f64>>,
        momenta: Option<PyReadonlyArray2<'_, f64>>,
        masses: Option<PyReadonlyArray1<'_, f64>>,
        magmoms: Option<PyReadonlyArray1<'_, f64>>,
        charges: Option<PyReadonlyArray1<'_, f64>>,
        tags: Option<PyReadonlyArray1<'_, i32>>,
        fixed_indices: Option<Vec<u32>>,
        constraints: Option<&Bound<'_, PyList>>,
        info: Option<&Bound<'_, PyDict>>,
        arrays: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let pos_shape = positions.shape();
        if pos_shape.len() != 2 || pos_shape[1] != 3 {
            return Err(PyValueError::new_err("positions must have shape (N, 3)"));
        }
        let n = pos_shape[0];
        let nums: Vec<i32> = numbers.as_array().iter().copied().collect();
        if nums.len() != n {
            return Err(PyValueError::new_err("numbers length must match positions rows"));
        }
        let pos_vec: Vec<f64> = positions.as_array().iter().copied().collect();

        let cell_arr = match cell {
            Some(c) => {
                if c.shape() != [3, 3] {
                    return Err(PyValueError::new_err("cell must have shape (3, 3)"));
                }
                let v: Vec<f64> = c.as_array().iter().copied().collect();
                let mut arr = [0.0f64; 9];
                arr.copy_from_slice(&v);
                Some(arr)
            }
            None => None,
        };

        let conv_n3 = |opt: Option<PyReadonlyArray2<'_, f64>>, name: &str| -> PyResult<Option<Vec<f64>>> {
            match opt {
                Some(a) => {
                    if a.shape() != [n, 3] {
                        return Err(PyValueError::new_err(format!("{name} must have shape ({n}, 3)")));
                    }
                    Ok(Some(a.as_array().iter().copied().collect()))
                }
                None => Ok(None),
            }
        };

        let stress_arr = match stress {
            Some(s) => {
                if s.shape() != [6] {
                    return Err(PyValueError::new_err("stress must have shape (6,)"));
                }
                let v: Vec<f64> = s.as_array().iter().copied().collect();
                let mut arr = [0.0f64; 6];
                arr.copy_from_slice(&v);
                Some(arr)
            }
            None => None,
        };

        let conv_n = |opt: Option<PyReadonlyArray1<'_, f64>>, name: &str| -> PyResult<Option<Vec<f64>>> {
            match opt {
                Some(a) => {
                    if a.shape() != [n] {
                        return Err(PyValueError::new_err(format!("{name} must have shape ({n},)")));
                    }
                    Ok(Some(a.as_array().iter().copied().collect()))
                }
                None => Ok(None),
            }
        };

        let tags_vec = match tags {
            Some(t) => {
                if t.shape() != [n] {
                    return Err(PyValueError::new_err(format!("tags must have shape ({n},)")));
                }
                Some(t.as_array().iter().copied().collect())
            }
            None => None,
        };

        let mut constraint_vec = Vec::new();
        if let Some(list) = constraints {
            constraint_vec.extend(py_to_constraints(list)?);
        }
        if let Some(indices) = fixed_indices
            && !indices.is_empty()
        {
            constraint_vec.push(Constraint::FixAtoms { indices });
        }

        let mut info_map = std::collections::BTreeMap::new();
        if let Some(d) = info {
            for (k, v) in d.iter() {
                let key = k.extract::<String>()?;
                info_map.insert(key, py_to_meta(&v)?);
            }
        }

        let mut arrays_map = std::collections::BTreeMap::new();
        if let Some(d) = arrays {
            for (k, v) in d.iter() {
                let key = k.extract::<String>()?;
                arrays_map.insert(key, py_to_array_data(&v, n)?);
            }
        }

        let frame = RustFrame {
            numbers: nums,
            positions: pos_vec,
            cell: cell_arr,
            pbc: [pbc.0, pbc.1, pbc.2],
            energy,
            free_energy,
            forces: conv_n3(forces, "forces")?,
            stress: stress_arr,
            velocities: conv_n3(velocities, "velocities")?,
            momenta: conv_n3(momenta, "momenta")?,
            masses: conv_n(masses, "masses")?,
            magmoms: conv_n(magmoms, "magmoms")?,
            charges: conv_n(charges, "charges")?,
            tags: tags_vec,
            constraints: constraint_vec,
            info: info_map,
            arrays: arrays_map,
        };
        frame.validate().map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: frame })
    }

    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.n_atoms()
    }

    #[getter]
    fn numbers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.inner.numbers.to_pyarray(py)
    }

    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.inner.n_atoms();
        PyArray1::from_slice(py, &self.inner.positions)
            .reshape([n, 3])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[getter]
    fn cell<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match self.inner.cell {
            Some(ref c) => Ok(Some(
                PyArray1::from_slice(py, c)
                    .reshape([3, 3])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    #[getter]
    fn pbc(&self) -> (bool, bool, bool) {
        (self.inner.pbc[0], self.inner.pbc[1], self.inner.pbc[2])
    }

    #[getter]
    fn energy(&self) -> Option<f64> {
        self.inner.energy
    }

    #[getter]
    fn free_energy(&self) -> Option<f64> {
        self.inner.free_energy
    }

    #[getter]
    fn forces<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let n = self.inner.n_atoms();
        match self.inner.forces {
            Some(ref f) => Ok(Some(
                PyArray1::from_slice(py, f)
                    .reshape([n, 3])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    #[getter]
    fn stress<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.stress.as_ref().map(|s| s.to_pyarray(py))
    }

    #[getter]
    fn velocities<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let n = self.inner.n_atoms();
        match self.inner.velocities {
            Some(ref v) => Ok(Some(
                PyArray1::from_slice(py, v)
                    .reshape([n, 3])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    #[getter]
    fn momenta<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let n = self.inner.n_atoms();
        match self.inner.momenta {
            Some(ref m) => Ok(Some(
                PyArray1::from_slice(py, m)
                    .reshape([n, 3])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    #[getter]
    fn masses<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.masses.as_ref().map(|v| v.to_pyarray(py))
    }

    #[getter]
    fn magmoms<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.magmoms.as_ref().map(|v| v.to_pyarray(py))
    }

    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.charges.as_ref().map(|v| v.to_pyarray(py))
    }

    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i32>>> {
        self.inner.tags.as_ref().map(|v| v.to_pyarray(py))
    }

    #[getter]
    fn fixed_indices(&self) -> Vec<usize> {
        self.inner.fixed_indices()
    }

    #[getter]
    fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .constraints
            .iter()
            .map(|c| constraint_to_py(py, c))
            .collect()
    }

    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.info {
            d.set_item(k, meta_to_py(py, v)?)?;
        }
        Ok(d)
    }

    #[getter]
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.arrays {
            d.set_item(k, array_data_to_py(py, v)?)?;
        }
        Ok(d)
    }

    #[pyo3(signature = (exclude_fixed = true))]
    fn fmax(&self, exclude_fixed: bool) -> Option<f64> {
        self.inner.fmax(exclude_fixed)
    }

    fn __repr__(&self) -> String {
        format!(
            "Frame(n_atoms={}, energy={:?})",
            self.inner.n_atoms(),
            self.inner.energy
        )
    }
}

#[pyclass(name = "FrameBatch")]
struct PyFrameBatch {
    inner: FrameBatchF32,
}

#[pymethods]
impl PyFrameBatch {
    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.n_atoms
    }

    #[getter]
    fn pbc(&self) -> (bool, bool, bool) {
        (self.inner.pbc[0], self.inner.pbc[1], self.inner.pbc[2])
    }

    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        PyArray1::from_slice(py, &self.inner.positions)
            .reshape([self.inner.count, self.inner.n_atoms, 3])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[getter]
    fn cells<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        PyArray1::from_slice(py, &self.inner.cells)
            .reshape([self.inner.count, 3, 3])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[getter]
    fn numbers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.inner.numbers.to_pyarray(py)
    }

    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<i32>>>> {
        match self.inner.tags {
            Some(ref t) => Ok(Some(
                PyArray1::from_slice(py, t)
                    .reshape([self.inner.count, self.inner.n_atoms])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    #[getter]
    fn fixed_mask<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<u8>>>> {
        match self.inner.fixed_mask {
            Some(ref fm) => Ok(Some(
                PyArray1::from_slice(py, fm)
                    .reshape([self.inner.count, self.inner.n_atoms])
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    #[getter]
    fn energy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.energy.to_pyarray(py)
    }

    #[getter]
    fn fmax<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.fmax.to_pyarray(py)
    }

    #[pyo3(signature = (
        path,
        name,
        format,
        *,
        start = 0,
        n_frames_total = None,
        frame_indices = None,
        codec = "raw",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn encode_cwb1<'py>(
        &self,
        py: Python<'py>,
        path: &str,
        name: &str,
        format: &str,
        start: usize,
        n_frames_total: Option<usize>,
        frame_indices: Option<Vec<i32>>,
        codec: &str,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let pos_codec = PositionCodec::parse_name(codec).ok_or_else(|| {
            PyValueError::new_err(format!("unknown codec '{codec}' (expected raw or qdelta16)"))
        })?;
        let fi_ref = frame_indices.as_deref();
        let meta = Cwb1Meta {
            start,
            n_frames_total: n_frames_total.unwrap_or(self.inner.count),
            path,
            name,
            format,
            frame_indices: fi_ref,
        };
        let bytes = py
            .allow_threads(|| rust_encode_cwb1(&self.inner, &meta, pos_codec))
            .map_err(|e| to_py_err(py, e))?;
        Ok(PyBytes::new(py, &bytes))
    }
}

enum ReaderBackend {
    ExtXyz(ExtXyzReader),
    AseTraj(AseTrajReader),
    Poscar(RustFrame),
}

#[pyclass(name = "Reader")]
struct PyReader {
    backend: Arc<ReaderBackend>,
    format: FormatKind,
    n_frames: usize,
    scan_completed: bool,
    file_incomplete: bool,
    warnings: Vec<String>,
}

#[pymethods]
impl PyReader {
    #[getter]
    fn format(&self) -> &'static str {
        self.format.as_str()
    }

    #[getter]
    fn scan_completed(&self) -> bool {
        self.scan_completed
    }

    #[getter]
    fn file_incomplete(&self) -> bool {
        self.file_incomplete
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    fn __len__(&self) -> usize {
        self.n_frames
    }

    fn __getitem__(&self, py: Python<'_>, index: i64) -> PyResult<PyFrame> {
        self.read_frame(py, index)
    }

    fn read_frame(&self, py: Python<'_>, index: i64) -> PyResult<PyFrame> {
        let backend = Arc::clone(&self.backend);
        let frame = py
            .allow_threads(|| match backend.as_ref() {
                ReaderBackend::ExtXyz(r) => r.read_frame(index),
                ReaderBackend::AseTraj(r) => r.read_frame(index),
                ReaderBackend::Poscar(f) => {
                    let resolved = FrameSelection::Single(index).resolve(1)?;
                    let _ = resolved;
                    Ok(f.clone())
                }
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(PyFrame { inner: frame })
    }

    #[pyo3(signature = (select = "all"))]
    fn read_batch(&self, py: Python<'_>, select: &str) -> PyResult<PyFrameBatch> {
        let selection = parse_selection(select)?;
        let backend = Arc::clone(&self.backend);
        let total = self.n_frames;
        let batch = py
            .allow_threads(|| -> strucio_core::Result<FrameBatchF32> {
                let indices = selection.resolve(total)?;
                let mut frames = Vec::with_capacity(indices.len());
                for idx in indices {
                    let f = match backend.as_ref() {
                        ReaderBackend::ExtXyz(r) => r.read_frame(idx as i64)?,
                        ReaderBackend::AseTraj(r) => r.read_frame(idx as i64)?,
                        ReaderBackend::Poscar(f) => f.clone(),
                    };
                    frames.push(f);
                }
                FrameBatchF32::from_frames(&frames)
            })
            .map_err(|e| to_py_err(py, e))?;
        Ok(PyFrameBatch { inner: batch })
    }

    fn energies(&self, py: Python<'_>) -> PyResult<Vec<Option<f64>>> {
        let backend = Arc::clone(&self.backend);
        py.allow_threads(|| match backend.as_ref() {
            ReaderBackend::ExtXyz(r) => {
                let mut out = Vec::with_capacity(r.len());
                for i in 0..r.len() {
                    out.push(r.read_frame(i as i64)?.energy);
                }
                Ok(out)
            }
            ReaderBackend::AseTraj(r) => r.energies(None),
            ReaderBackend::Poscar(f) => Ok(vec![f.energy]),
        })
        .map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (exclude_fixed = true))]
    fn fmax_all(&self, py: Python<'_>, exclude_fixed: bool) -> PyResult<Vec<Option<f64>>> {
        let backend = Arc::clone(&self.backend);
        py.allow_threads(|| match backend.as_ref() {
            ReaderBackend::ExtXyz(r) => {
                let mut out = Vec::with_capacity(r.len());
                for i in 0..r.len() {
                    out.push(r.read_frame(i as i64)?.fmax(exclude_fixed));
                }
                Ok(out)
            }
            ReaderBackend::AseTraj(r) => r.fmax_all(exclude_fixed, None),
            ReaderBackend::Poscar(f) => Ok(vec![f.fmax(exclude_fixed)]),
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyclass(name = "ExportJob")]
struct PyExportJob {
    inner: Mutex<Option<RustExportJob>>,
    cancel: CancelHandle,
}

#[pymethods]
impl PyExportJob {
    fn progress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("ExportJob mutex poisoned"))?;
        let job = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("ExportJob already awaited"))?;
        let p = job.progress();
        let d = PyDict::new(py);
        d.set_item("state", format!("{:?}", p.state))?;
        d.set_item("frames_total", p.frames_total)?;
        d.set_item("frames_read", p.frames_read)?;
        d.set_item("frames_written", p.frames_written)?;
        d.set_item("bytes_written", p.bytes_written)?;
        d.set_item("inflight_bytes", p.inflight_bytes)?;
        Ok(d)
    }

    fn cancel(&self) {
        self.cancel.cancel();
    }

    fn wait(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let job = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("ExportJob mutex poisoned"))?;
            guard
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("ExportJob already awaited"))?
        };
        let res = py
            .allow_threads(|| job.wait())
            .map_err(|e| to_py_err(py, e))?;
        export_result_to_py(py, res)
    }
}

#[pyclass(name = "AsyncWriter")]
struct PyAsyncWriter {
    inner: Mutex<Option<RustAsyncWriter>>,
    cancel: CancelHandle,
}

#[pymethods]
impl PyAsyncWriter {
    #[new]
    #[pyo3(signature = (
        output_path,
        *,
        format = None,
        compress = "none",
        zstd_level = 3,
        workers = 0,
        energy_max = None,
        fmax_max = None,
        direct = false,
        atomic = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        output_path: &str,
        format: Option<&str>,
        compress: &str,
        zstd_level: i32,
        workers: usize,
        energy_max: Option<f64>,
        fmax_max: Option<f64>,
        direct: bool,
        atomic: bool,
    ) -> PyResult<Self> {
        let out = PathBuf::from(output_path);
        let fmt = resolve_out_format(&out, format)?;
        let compression = parse_compression(compress, zstd_level)?;
        let mut opts = ExportOptions::new(fmt);
        opts.compression = compression;
        opts.workers = workers;
        opts.energy_max = energy_max;
        opts.fmax_max = fmax_max;
        opts.poscar_direct = direct;
        opts.atomic = atomic;
        let writer = py
            .allow_threads(|| RustAsyncWriter::create(&out, opts, BackpressurePolicy::Block))
            .map_err(|e| to_py_err(py, e))?;
        let cancel = writer.cancel_handle();
        Ok(Self {
            inner: Mutex::new(Some(writer)),
            cancel,
        })
    }

    #[pyo3(signature = (frame, *, timeout_ms = None))]
    fn push(&self, py: Python<'_>, frame: &PyFrame, timeout_ms: Option<u64>) -> PyResult<bool> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("AsyncWriter mutex poisoned"))?;
        let writer = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("AsyncWriter already finished"))?;
        let policy = match timeout_ms {
            Some(ms) => BackpressurePolicy::WaitTimeout(Duration::from_millis(ms)),
            None => BackpressurePolicy::Block,
        };
        let cloned = frame.inner.clone();
        let res = py.allow_threads(|| writer.push_with_policy(cloned, policy));
        match res {
            Ok(()) => Ok(true),
            Err(PushError::Timeout) | Err(PushError::Full) => Ok(false),
            Err(PushError::Closed) => Err(PyRuntimeError::new_err("writer closed")),
            Err(PushError::Cancelled) => Err(StrucioCancelledError::new_err("writer cancelled")),
            Err(PushError::Failed(e)) => Err(to_py_err_ref(py, &e)),
        }
    }

    fn cancel(&self) {
        self.cancel.cancel();
    }

    fn finish(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let writer = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("AsyncWriter mutex poisoned"))?;
            guard
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("AsyncWriter already finished"))?
        };
        let res = py
            .allow_threads(|| writer.finish())
            .map_err(|e| to_py_err(py, e))?;
        export_result_to_py(py, res)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if exc_type.is_some() {
            let _ = self.cancel();
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("AsyncWriter mutex poisoned"))?;
            if let Some(w) = guard.take() {
                let _ = py.allow_threads(|| w.finish());
            }
            return Ok(false);
        }
        let has_writer = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("AsyncWriter mutex poisoned"))?
            .is_some();
        if has_writer {
            let _ = self.finish(py)?;
        }
        Ok(false)
    }
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn detect_format(path: &str) -> Option<&'static str> {
    rust_detect_format(Path::new(path)).map(FormatKind::as_str)
}

#[pyfunction]
#[pyo3(signature = (path, *, cancel = None))]
fn open(py: Python<'_>, path: &str, cancel: Option<&PyCancelToken>) -> PyResult<PyReader> {
    let p = PathBuf::from(path);
    let token = cancel.map(|c| Arc::clone(&c.inner));
    let opened = py
        .allow_threads(|| -> strucio_core::Result<(ReaderBackend, FormatKind, usize, bool, bool, Vec<String>)> {
            if is_legacy_pickle_traj(&p) {
                return Err(RustError::unsupported(
                    "pickle_traj",
                    "legacy pickle .traj files are not parsed in Rust",
                    Some("ase"),
                ));
            }
            let fmt = rust_detect_format(&p)
                .ok_or_else(|| RustError::FormatDetection(p.clone()))?;
            let tok_ref = token.as_deref();
            match fmt {
                FormatKind::ExtXyz | FormatKind::Xyz => {
                    let r = ExtXyzReader::open(&p, tok_ref)?;
                    let rep = r.report();
                    let scan_completed = rep.scan_completed;
                    let file_incomplete = rep.file_incomplete;
                    let warns = rep.warnings.iter().map(|w| format!("{w:?}")).collect();
                    let n = r.len();
                    Ok((
                        ReaderBackend::ExtXyz(r),
                        fmt,
                        n,
                        scan_completed,
                        file_incomplete,
                        warns,
                    ))
                }
                FormatKind::AseTraj => {
                    let r = AseTrajReader::open(&p, tok_ref)?;
                    let rep = r.report();
                    let scan_completed = rep.scan_completed;
                    let file_incomplete = rep.file_incomplete;
                    let warns = rep.warnings.iter().map(|w| format!("{w:?}")).collect();
                    let n = r.len();
                    Ok((
                        ReaderBackend::AseTraj(r),
                        fmt,
                        n,
                        scan_completed,
                        file_incomplete,
                        warns,
                    ))
                }
                FormatKind::Poscar => {
                    let f = poscar::read_path(&p)?;
                    Ok((ReaderBackend::Poscar(f), fmt, 1, true, false, Vec::new()))
                }
                other => Err(RustError::unsupported(
                    other.as_str(),
                    "native reader for this format is not yet implemented",
                    Some("ase"),
                )),
            }
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyReader {
        backend: Arc::new(opened.0),
        format: opened.1,
        n_frames: opened.2,
        scan_completed: opened.3,
        file_incomplete: opened.4,
        warnings: opened.5,
    })
}

#[pyfunction]
#[pyo3(signature = (
    input_path,
    output_path,
    *,
    format = None,
    select = "all",
    compress = "none",
    zstd_level = 3,
    workers = 0,
    energy_max = None,
    fmax_max = None,
    direct = false,
    atomic = true,
))]
#[allow(clippy::too_many_arguments)]
fn export_async(
    py: Python<'_>,
    input_path: &str,
    output_path: &str,
    format: Option<&str>,
    select: &str,
    compress: &str,
    zstd_level: i32,
    workers: usize,
    energy_max: Option<f64>,
    fmax_max: Option<f64>,
    direct: bool,
    atomic: bool,
) -> PyResult<PyExportJob> {
    let inp = PathBuf::from(input_path);
    let out = PathBuf::from(output_path);
    let selection = parse_selection(select)?;
    let compression = parse_compression(compress, zstd_level)?;
    let fmt = resolve_out_format(&out, format)?;
    let mut opts = ExportOptions::new(fmt);
    opts.selection = selection;
    opts.compression = compression;
    opts.workers = workers;
    opts.energy_max = energy_max;
    opts.fmax_max = fmax_max;
    opts.poscar_direct = direct;
    opts.atomic = atomic;
    let job = py
        .allow_threads(|| RustExportJob::from_file(&inp, &out, opts))
        .map_err(|e| to_py_err(py, e))?;
    let cancel = job.cancel_handle();
    Ok(PyExportJob {
        inner: Mutex::new(Some(job)),
        cancel,
    })
}

#[pyfunction]
fn decode_cwb1<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let dec = py
        .allow_threads(|| rust_decode_cwb1(data))
        .map_err(|e| to_py_err(py, e))?;
    let h = dec.header;
    let d = PyDict::new(py);
    let hdr_json = serde_json::to_string(&h).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let py_json = py.import("json")?;
    let hdr_obj = py_json.call_method1("loads", (hdr_json,))?;
    d.set_item("header", hdr_obj)?;
    d.set_item(
        "positions",
        PyArray1::from_slice(py, &dec.positions)
            .reshape([h.count, h.n_atoms, 3])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )?;
    d.set_item(
        "cells",
        PyArray1::from_slice(py, &dec.cells)
            .reshape([h.count, 3, 3])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )?;
    d.set_item("energy", dec.energy.to_pyarray(py))?;
    d.set_item("fmax", dec.fmax.to_pyarray(py))?;
    match dec.frame_indices {
        Some(fi) => d.set_item("frame_indices", fi.to_pyarray(py))?,
        None => d.set_item("frame_indices", py.None())?,
    }
    match dec.tags {
        Some(t) => d.set_item(
            "tags",
            PyArray1::from_slice(py, &t)
                .reshape([h.count, h.n_atoms])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?,
        None => d.set_item("tags", py.None())?,
    }
    match dec.fixed_mask {
        Some(fm) => d.set_item(
            "fixed_mask",
            PyArray1::from_slice(py, &fm)
                .reshape([h.count, h.n_atoms])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?,
        None => d.set_item("fixed_mask", py.None())?,
    }
    Ok(d)
}

#[pyfunction]
fn decode_cws_stream<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Vec<Py<PyAny>>> {
    let recs = py
        .allow_threads(|| rust_decode_cws_stream(data))
        .map_err(|e| to_py_err(py, e))?;
    let py_json = py.import("json")?;
    let mut out = Vec::with_capacity(recs.len());
    for rec in recs {
        match rec {
            StreamRecord::Chunk(payload) => {
                let b = PyBytes::new(py, &payload);
                out.push(PyTuple::new(py, [PyString::new(py, "chunk").into_any(), b.into_any()])?.into_any().unbind());
            }
            StreamRecord::Done(val) => {
                let s = serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                let obj = py_json.call_method1("loads", (s,))?;
                out.push(PyTuple::new(py, [PyString::new(py, "done").into_any(), obj])?.into_any().unbind());
            }
            StreamRecord::Error { code, message, .. } => {
                let mut m: HashMap<&str, &str> = HashMap::new();
                m.insert("code", &code);
                m.insert("message", &message);
                let obj = m.into_pyobject(py)?;
                out.push(PyTuple::new(py, [PyString::new(py, "error").into_any(), obj.into_any()])?.into_any().unbind());
            }
        }
    }
    Ok(out)
}

#[pyfunction]
fn encode_cws_header<'py>(py: Python<'py>) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &rust_encode_cws_header())
}

#[pyfunction]
fn encode_cws_chunk<'py>(py: Python<'py>, payload: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let b = rust_encode_cws_chunk(payload).map_err(|e| to_py_err(py, e))?;
    Ok(PyBytes::new(py, &b))
}

#[pyfunction]
fn encode_cws_done<'py>(py: Python<'py>, n_frames: usize) -> PyResult<Bound<'py, PyBytes>> {
    let b = rust_encode_cws_done(n_frames).map_err(|e| to_py_err(py, e))?;
    Ok(PyBytes::new(py, &b))
}

#[pyfunction]
fn encode_cws_error<'py>(
    py: Python<'py>,
    code: &str,
    message: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let b = rust_encode_cws_error(code, message).map_err(|e| to_py_err(py, e))?;
    Ok(PyBytes::new(py, &b))
}

#[pymodule]
fn _strucio(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("StrucioError", py.get_type::<StrucioError>())?;
    m.add("StrucioParseError", py.get_type::<StrucioParseError>())?;
    m.add(
        "StrucioUnsupportedError",
        py.get_type::<StrucioUnsupportedError>(),
    )?;
    m.add(
        "StrucioCancelledError",
        py.get_type::<StrucioCancelledError>(),
    )?;
    m.add("StrucioIoError", py.get_type::<StrucioIoError>())?;

    m.add_class::<PyCancelToken>()?;
    m.add_class::<PyFrame>()?;
    m.add_class::<PyFrameBatch>()?;
    m.add_class::<PyReader>()?;
    m.add_class::<PyExportJob>()?;
    m.add_class::<PyAsyncWriter>()?;

    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(detect_format, m)?)?;
    m.add_function(wrap_pyfunction!(open, m)?)?;
    m.add_function(wrap_pyfunction!(export_async, m)?)?;
    m.add_function(wrap_pyfunction!(decode_cwb1, m)?)?;
    m.add_function(wrap_pyfunction!(decode_cws_stream, m)?)?;
    m.add_function(wrap_pyfunction!(encode_cws_header, m)?)?;
    m.add_function(wrap_pyfunction!(encode_cws_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(encode_cws_done, m)?)?;
    m.add_function(wrap_pyfunction!(encode_cws_error, m)?)?;
    Ok(())
}
