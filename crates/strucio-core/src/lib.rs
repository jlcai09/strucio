//! Core Rust data model, format parsers/writers, and geometry utilities for `strucio`.

pub mod detect;
pub mod elements;
pub mod error;
pub mod export;
pub mod formats;
pub mod io;
pub mod metrics;
pub mod model;

pub use detect::{detect_format, is_legacy_pickle_traj, is_legacy_pickle_traj_header};
pub use elements::{number_for_symbol, symbol_for_number};
pub use error::{Result, StrucioError};
pub use export::{Compression, ExportOptions, TempAtomicFile, export_frames_sync};
pub use formats::ase_traj::{AseTrajReader, AseTrajWriter};
pub use formats::extxyz::ExtXyzReader;
pub use io::{CancelToken, FrameSelection, IoMode, ParseWarning, ReadOptions, ScanReport};
pub use metrics::{
    cartesian_to_fractional, cell_volume, compute_fmax, det3, fractional_to_cartesian, inv3,
    is_nonzero_cell,
};
pub use model::{ArrayData, Constraint, FormatKind, Frame, FrameBatchF32, MetaValue, Volume};
