//! Unified runtime reader dispatch across all readable formats in `strucio-core`.

use std::path::{Path, PathBuf};

use crate::detect::detect_format;
use crate::error::{Result, StrucioError};
#[cfg(feature = "ase-db")]
use crate::formats::ase_db::AseDbReader;
use crate::formats::ase_traj::AseTrajReader;
use crate::formats::chgcar::ChgcarReader;
use crate::formats::cif::CifReader;
use crate::formats::cube::CubeReader;
use crate::formats::dmol_arc::DmolArcReader;
use crate::formats::extxyz::ExtXyzReader;
use crate::formats::lammps::{LammpsDataReader, LammpsDumpReader};
use crate::formats::outcar::OutcarReader;
use crate::formats::pdb::PdbReader;
use crate::formats::poscar;
use crate::formats::vasprun_xml::VasprunXmlReader;
use crate::formats::xdatcar::XdatcarReader;
use crate::formats::xsd::XsdReader;
use crate::formats::xsf::XsfReader;
use crate::io::{CancelToken, ScanReport};
use crate::model::{FormatKind, Frame, Volume};

/// Unified handle over any readable structure/trajectory/volume file.
#[derive(Debug)]
pub enum AnyReader {
    ExtXyz(ExtXyzReader),
    AseTraj(AseTrajReader),
    Single {
        path: PathBuf,
        format: FormatKind,
        frame: Frame,
    },
    #[cfg(feature = "ase-db")]
    AseDb(AseDbReader),
    Xsd(XsdReader),
    Xdatcar(XdatcarReader),
    Outcar(OutcarReader),
    Cif(CifReader),
    LammpsDump(LammpsDumpReader),
    LammpsData(LammpsDataReader),
    Cube(CubeReader),
    Chgcar(ChgcarReader),
    VasprunXml(VasprunXmlReader),
    DmolArc(DmolArcReader),
    Pdb(PdbReader),
    Xsf(XsfReader),
}

impl AnyReader {
    /// Open a file using explicit `format` or automatic detection via [`detect_format`].
    pub fn open<P: AsRef<Path>>(
        path: P,
        format: Option<FormatKind>,
        cancel: Option<&CancelToken>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let fmt = format
            .or_else(|| detect_format(path))
            .ok_or_else(|| {
                StrucioError::unsupported(
                    "unknown",
                    format!("cannot detect format for '{}'", path.display()),
                    Some("ase"),
                )
            })?;
        match fmt {
            FormatKind::ExtXyz | FormatKind::Xyz => Ok(Self::ExtXyz(ExtXyzReader::open(path, cancel)?)),
            FormatKind::AseTraj => Ok(Self::AseTraj(AseTrajReader::open(path, cancel)?)),
            FormatKind::Poscar => Ok(Self::Single {
                path: path.to_path_buf(),
                format: FormatKind::Poscar,
                frame: poscar::read_path(path)?,
            }),
            #[cfg(feature = "ase-db")]
            FormatKind::AseDb => Ok(Self::AseDb(AseDbReader::open(path)?)),
            #[cfg(not(feature = "ase-db"))]
            FormatKind::AseDb => Err(StrucioError::unsupported(
                "ase-db",
                "built without the `ase-db` feature",
                Some("ase"),
            )),
            FormatKind::Xsd => Ok(Self::Xsd(XsdReader::open(path)?)),
            FormatKind::Xdatcar => Ok(Self::Xdatcar(XdatcarReader::open(path)?)),
            FormatKind::Outcar => Ok(Self::Outcar(OutcarReader::open(path)?)),
            FormatKind::Cif => Ok(Self::Cif(CifReader::open(path)?)),
            FormatKind::LammpsDump => Ok(Self::LammpsDump(LammpsDumpReader::open(path)?)),
            FormatKind::LammpsData => Ok(Self::LammpsData(LammpsDataReader::open(path)?)),
            FormatKind::Cube => Ok(Self::Cube(CubeReader::open(path)?)),
            FormatKind::Chgcar => Ok(Self::Chgcar(ChgcarReader::open(path)?)),
            FormatKind::VasprunXml => Ok(Self::VasprunXml(VasprunXmlReader::open(path)?)),
            FormatKind::DmolArc => Ok(Self::DmolArc(DmolArcReader::open(path)?)),
            FormatKind::Pdb => Ok(Self::Pdb(PdbReader::open(path)?)),
            FormatKind::Xsf => Ok(Self::Xsf(XsfReader::open(path)?)),
            FormatKind::FlashTraj => Err(StrucioError::unsupported(
                "flashtraj",
                "FlashTraj directory reader is not yet enabled",
                Some("flashtraj"),
            )),
        }
    }

    pub fn format(&self) -> FormatKind {
        match self {
            Self::ExtXyz(_) => FormatKind::ExtXyz,
            Self::AseTraj(_) => FormatKind::AseTraj,
            Self::Single { format, .. } => *format,
            #[cfg(feature = "ase-db")]
            Self::AseDb(_) => FormatKind::AseDb,
            Self::Xsd(_) => FormatKind::Xsd,
            Self::Xdatcar(_) => FormatKind::Xdatcar,
            Self::Outcar(_) => FormatKind::Outcar,
            Self::Cif(_) => FormatKind::Cif,
            Self::LammpsDump(_) => FormatKind::LammpsDump,
            Self::LammpsData(_) => FormatKind::LammpsData,
            Self::Cube(_) => FormatKind::Cube,
            Self::Chgcar(_) => FormatKind::Chgcar,
            Self::VasprunXml(_) => FormatKind::VasprunXml,
            Self::DmolArc(_) => FormatKind::DmolArc,
            Self::Pdb(_) => FormatKind::Pdb,
            Self::Xsf(_) => FormatKind::Xsf,
        }
    }

    pub fn path(&self) -> &Path {
        match self {
            Self::ExtXyz(r) => r.path(),
            Self::AseTraj(r) => r.path(),
            Self::Single { path, .. } => path.as_path(),
            #[cfg(feature = "ase-db")]
            Self::AseDb(r) => r.path(),
            Self::Xsd(r) => r.path(),
            Self::Xdatcar(r) => r.path(),
            Self::Outcar(r) => r.path(),
            Self::Cif(r) => r.path(),
            Self::LammpsDump(r) => r.path(),
            Self::LammpsData(r) => r.path(),
            Self::Cube(r) => r.path(),
            Self::Chgcar(r) => r.path(),
            Self::VasprunXml(r) => r.path(),
            Self::DmolArc(r) => r.path(),
            Self::Pdb(r) => r.path(),
            Self::Xsf(r) => r.path(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::ExtXyz(r) => r.len(),
            Self::AseTraj(r) => r.len(),
            Self::Single { .. } => 1,
            #[cfg(feature = "ase-db")]
            Self::AseDb(r) => r.len(),
            Self::Xsd(r) => r.len(),
            Self::Xdatcar(r) => r.len(),
            Self::Outcar(r) => r.len(),
            Self::Cif(r) => r.len(),
            Self::LammpsDump(r) => r.len(),
            Self::LammpsData(r) => r.len(),
            Self::Cube(r) => r.len(),
            Self::Chgcar(r) => r.len(),
            Self::VasprunXml(r) => r.len(),
            Self::DmolArc(r) => r.len(),
            Self::Pdb(r) => r.len(),
            Self::Xsf(r) => r.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read_frame(&self, index: usize) -> Result<Frame> {
        match self {
            Self::ExtXyz(r) => r.read_frame(index as i64),
            Self::AseTraj(r) => r.read_frame(index as i64),
            Self::Single { frame, .. } => {
                if index == 0 {
                    Ok(frame.clone())
                } else {
                    Err(StrucioError::IndexOutOfBounds {
                        index: index as i64,
                        len: 1,
                    })
                }
            }
            #[cfg(feature = "ase-db")]
            Self::AseDb(r) => r.read_frame(index),
            Self::Xsd(r) => r.read_frame(index),
            Self::Xdatcar(r) => r.read_frame(index),
            Self::Outcar(r) => r.read_frame(index),
            Self::Cif(r) => r.read_frame(index),
            Self::LammpsDump(r) => r.read_frame(index),
            Self::LammpsData(r) => r.read_frame(index),
            Self::Cube(r) => r.read_frame(index),
            Self::Chgcar(r) => r.read_frame(index),
            Self::VasprunXml(r) => r.read_frame(index),
            Self::DmolArc(r) => r.read_frame(index),
            Self::Pdb(r) => r.read_frame(index),
            Self::Xsf(r) => r.read_frame(index),
        }
    }

    /// Optional fast batch reader returning a fixed-topology `FrameBatchF32`.
    /// Returns `Ok(None)` if the format does not provide a fast batch path or
    /// if the requested frames do not share uniform topology (`numbers`, `pbc`).
    pub fn read_batch_f32(&self, indices: &[usize]) -> Result<Option<crate::FrameBatchF32>> {
        match self {
            Self::AseTraj(r) => r.read_batch_f32(indices, true),
            _ => Ok(None),
        }
    }

    pub fn report(&self) -> Option<&ScanReport> {
        match self {
            Self::ExtXyz(r) => Some(r.report()),
            Self::AseTraj(r) => Some(r.report()),
            _ => None,
        }
    }

    pub fn energies(&self) -> Result<Vec<Option<f64>>> {
        match self {
            Self::AseTraj(r) => r.energies(None),
            Self::Single { frame, .. } => Ok(vec![frame.energy]),
            #[cfg(feature = "ase-db")]
            Self::AseDb(r) => r.energies(),
            Self::Outcar(r) => Ok(r.energies()),
            other => {
                let mut out = Vec::with_capacity(other.len());
                for i in 0..other.len() {
                    out.push(other.read_frame(i)?.energy);
                }
                Ok(out)
            }
        }
    }

    pub fn fmax_all(&self, apply_constraint: bool, cancel: Option<&CancelToken>) -> Result<Vec<Option<f64>>> {
        match self {
            Self::AseTraj(r) => r.fmax_all(apply_constraint, cancel),
            other => {
                let mut out = Vec::with_capacity(other.len());
                for i in 0..other.len() {
                    if let Some(tok) = cancel {
                        tok.check()?;
                    }
                    out.push(other.read_frame(i)?.fmax(apply_constraint));
                }
                Ok(out)
            }
        }
    }

    pub fn volume(&self) -> Option<&Volume> {
        match self {
            Self::Cube(r) => Some(r.volume()),
            Self::Chgcar(r) => Some(r.volume()),
            _ => None,
        }
    }
}
