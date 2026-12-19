//! Core Rust data model, format parsers/writers, and geometry utilities for `strucio`.

pub mod detect;
pub mod elements;
pub mod error;
pub mod export;
pub mod formats;
pub mod io;
pub mod metrics;
pub mod model;
pub mod reader;

pub use detect::{detect_format, is_legacy_pickle_traj, is_legacy_pickle_traj_header};
pub use elements::{ATOMIC_MASSES, number_for_symbol, standard_atomic_weight, symbol_for_number};
pub use error::{Result, StrucioError};
pub use export::{Compression, ExportOptions, TempAtomicFile, export_frames_sync};
#[cfg(feature = "ase-db")]
pub use formats::ase_db::AseDbReader;
pub use formats::ase_traj::{AseTrajReader, AseTrajWriter};
pub use formats::chgcar::ChgcarReader;
pub use formats::cif::CifReader;
pub use formats::cube::CubeReader;
pub use formats::dmol_arc::DmolArcReader;
pub use formats::extxyz::ExtXyzReader;
pub use formats::lammps::{LammpsDataReader, LammpsDumpReader};
pub use formats::outcar::OutcarReader;
pub use formats::pdb::PdbReader;
pub use formats::vasprun_xml::VasprunXmlReader;
pub use formats::xdatcar::XdatcarReader;
pub use formats::xsd::{
    XsdReader, format_frame_into as format_xsd_frame_into,
    format_frame_with_template as format_xsd_with_template,
};
pub use formats::xsf::XsfReader;
pub use io::{CancelToken, FrameSelection, IoMode, ParseWarning, ReadOptions, ScanReport};
pub use metrics::{
    cartesian_to_fractional, cell_volume, compute_fmax, det3, fractional_to_cartesian, inv3,
    is_nonzero_cell,
};
pub use model::{ArrayData, Constraint, FormatKind, Frame, FrameBatchF32, MetaValue, Volume};
pub use reader::AnyReader;
