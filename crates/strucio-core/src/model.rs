use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

use crate::elements::symbol_for_number;
use crate::error::{Result, StrucioError};
use crate::metrics::compute_fmax;

/// Supported structure/trajectory formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FormatKind {
    Xyz,
    ExtXyz,
    Poscar,
    AseTraj,
    // Planned / recognized formats for detection & structured fallback errors
    AseDb,
    Xsd,
    Xdatcar,
    Outcar,
    FlashTraj,
    Cif,
    LammpsDump,
    LammpsData,
    Cube,
    Chgcar,
    VasprunXml,
    DmolArc,
    Pdb,
    Xsf,
}

impl FormatKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xyz => "xyz",
            Self::ExtXyz => "extxyz",
            Self::Poscar => "poscar",
            Self::AseTraj => "ase-traj",
            Self::AseDb => "ase-db",
            Self::Xsd => "xsd",
            Self::Xdatcar => "xdatcar",
            Self::Outcar => "outcar",
            Self::FlashTraj => "flashtraj",
            Self::Cif => "cif",
            Self::LammpsDump => "lammps-dump",
            Self::LammpsData => "lammps-data",
            Self::Cube => "cube",
            Self::Chgcar => "chgcar",
            Self::VasprunXml => "vasprun-xml",
            Self::DmolArc => "dmol-arc",
            Self::Pdb => "pdb",
            Self::Xsf => "xsf",
        }
    }

    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "xyz" => Some(Self::Xyz),
            "extxyz" | "ext-xyz" => Some(Self::ExtXyz),
            "poscar" | "contcar" | "vasp" => Some(Self::Poscar),
            "traj" | "ase-traj" | "ase_traj" | "ulm" => Some(Self::AseTraj),
            "db" | "ase-db" | "ase_db" | "sqlite" => Some(Self::AseDb),
            "xsd" | "xtd" => Some(Self::Xsd),
            "xdatcar" => Some(Self::Xdatcar),
            "outcar" => Some(Self::Outcar),
            "ftraj" | "flashtraj" => Some(Self::FlashTraj),
            "cif" => Some(Self::Cif),
            "lammps-dump" | "lammps-dump-text" | "dump" => Some(Self::LammpsDump),
            "lammps-data" | "lammps" => Some(Self::LammpsData),
            "cube" | "cub" => Some(Self::Cube),
            "chgcar" | "locpot" | "elfcar" => Some(Self::Chgcar),
            "vasp-xml" | "vasprun-xml" | "vasprun" => Some(Self::VasprunXml),
            "dmol-arc" | "arc" => Some(Self::DmolArc),
            "pdb" => Some(Self::Pdb),
            "xsf" => Some(Self::Xsf),
            _ => None,
        }
    }

    /// True if this format has a native Phase 1 reader/writer in `strucio-core`.
    pub fn is_implemented_phase1(self) -> bool {
        matches!(self, Self::Xyz | Self::ExtXyz | Self::Poscar | Self::AseTraj)
    }

    /// True if this format has a native reader in `strucio-core` (with current features).
    pub fn is_readable(self) -> bool {
        match self {
            Self::Xyz
            | Self::ExtXyz
            | Self::Poscar
            | Self::AseTraj
            | Self::Xsd
            | Self::Xdatcar
            | Self::Outcar
            | Self::Cif
            | Self::LammpsDump
            | Self::LammpsData
            | Self::Cube
            | Self::Chgcar
            | Self::VasprunXml
            | Self::DmolArc
            | Self::Pdb
            | Self::Xsf => true,
            #[cfg(feature = "ase-db")]
            Self::AseDb => true,
            #[cfg(not(feature = "ase-db"))]
            Self::AseDb => false,
            Self::FlashTraj => false,
        }
    }

    /// True if this format has a native writer in `strucio-core`.
    pub fn is_writable(self) -> bool {
        matches!(
            self,
            Self::Xyz | Self::ExtXyz | Self::Poscar | Self::AseTraj | Self::Xsd
        )
    }
}

/// First-class constraint representation preserving fixed atoms across formats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Constraint {
    /// Completely fixed atom indices (0-based), matching ASE `FixAtoms`.
    FixAtoms { indices: Vec<u32> },
    /// Per-axis Cartesian fix mask (`true` = fixed, matching POSCAR `F` inverse).
    FixCartesian { index: u32, mask: [bool; 3] },
    /// Per-axis fractional/scaled fix mask (`true` = fixed).
    FixScaled { index: u32, mask: [bool; 3] },
    /// Preserved raw JSON representation for unrecognized ASE constraints.
    Unknown { raw_json: String },
}

/// Compact typed metadata value for `Frame::info`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetaValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    IntVec(Vec<i64>),
    FloatVec(Vec<f64>),
    Matrix {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    },
    Json(serde_json::Value),
}

/// Typed contiguous per-atom array storage for `Frame::arrays`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ArrayData {
    I32 { cols: usize, data: Vec<i32> },
    I64 { cols: usize, data: Vec<i64> },
    F32 { cols: usize, data: Vec<f32> },
    F64 { cols: usize, data: Vec<f64> },
    Bool { cols: usize, data: Vec<u8> },
    Str { cols: usize, data: Vec<String> },
}

impl ArrayData {
    pub fn cols(&self) -> usize {
        match self {
            Self::I32 { cols, .. }
            | Self::I64 { cols, .. }
            | Self::F32 { cols, .. }
            | Self::F64 { cols, .. }
            | Self::Bool { cols, .. }
            | Self::Str { cols, .. } => *cols,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::I32 { data, .. } => data.len(),
            Self::I64 { data, .. } => data.len(),
            Self::F32 { data, .. } => data.len(),
            Self::F64 { data, .. } => data.len(),
            Self::Bool { data, .. } => data.len(),
            Self::Str { data, .. } => data.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Canonical `f64` Structure-of-Arrays frame representation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    /// Atomic numbers, length `N`.
    pub numbers: Vec<i32>,
    /// Flat row-major Cartesian coordinates in Å, length `3 * N`.
    pub positions: Vec<f64>,
    /// Row-major 3×3 lattice vectors `[ax, ay, az, bx, by, bz, cx, cy, cz]` in Å.
    pub cell: Option<[f64; 9]>,
    /// Periodic boundary conditions `[a, b, c]`.
    pub pbc: [bool; 3],

    // First-class physical quantities
    pub energy: Option<f64>,
    pub free_energy: Option<f64>,
    /// Flat row-major atomic forces in eV/Å, length `3 * N`.
    pub forces: Option<Vec<f64>>,
    /// Voigt 6-component stress `[xx, yy, zz, yz, xz, xy]` matching ASE convention.
    pub stress: Option<[f64; 6]>,
    pub velocities: Option<Vec<f64>>,
    pub momenta: Option<Vec<f64>>,
    pub magmoms: Option<Vec<f64>>,
    pub charges: Option<Vec<f64>>,
    pub tags: Option<Vec<i32>>,
    pub masses: Option<Vec<f64>>,

    /// First-class constraints preserving fixed atoms across formats.
    pub constraints: Vec<Constraint>,
    /// Arbitrary frame-level metadata (`info`).
    pub info: BTreeMap<String, MetaValue>,
    /// Arbitrary per-atom arrays (`arrays`).
    pub arrays: BTreeMap<String, ArrayData>,
}

impl Frame {
    pub fn new(numbers: Vec<i32>, positions: Vec<f64>) -> Result<Self> {
        let frame = Self {
            numbers,
            positions,
            ..Default::default()
        };
        frame.validate()?;
        Ok(frame)
    }

    #[inline]
    pub fn n_atoms(&self) -> usize {
        self.numbers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.numbers.is_empty()
    }

    pub fn symbols(&self) -> Vec<&'static str> {
        self.numbers.iter().map(|&z| symbol_for_number(z)).collect()
    }

    /// Validate contiguous buffer length invariants, atomic number bounds, and cell finiteness.
    pub fn validate(&self) -> Result<()> {
        let n = self.numbers.len();
        let n3 = n.checked_mul(3).ok_or_else(|| {
            StrucioError::InvalidData("atom count overflows coordinate length".to_string())
        })?;
        for (i, &z) in self.numbers.iter().enumerate() {
            if !(0..=118).contains(&z) {
                return Err(StrucioError::InvalidData(format!(
                    "atomic number {z} at atom {i} is outside valid range 0..=118"
                )));
            }
        }
        if let Some(cell) = self.cell
            && cell.iter().any(|v| !v.is_finite())
        {
            return Err(StrucioError::InvalidData(
                "cell contains non-finite values".to_string(),
            ));
        }
        if self.positions.len() != n3 {
            return Err(StrucioError::InvalidData(format!(
                "positions length {} does not match 3 * n_atoms ({})",
                self.positions.len(),
                n3
            )));
        }
        if let Some(ref f) = self.forces
            && f.len() != n3
        {
            return Err(StrucioError::InvalidData(format!(
                "forces length {} does not match 3 * n_atoms ({})",
                f.len(),
                n3
            )));
        }
        if let Some(ref v) = self.velocities
            && v.len() != n3
        {
            return Err(StrucioError::InvalidData(format!(
                "velocities length {} does not match 3 * n_atoms ({})",
                v.len(),
                n3
            )));
        }
        if let Some(ref m) = self.momenta
            && m.len() != n3
        {
            return Err(StrucioError::InvalidData(format!(
                "momenta length {} does not match 3 * n_atoms ({})",
                m.len(),
                n3
            )));
        }
        if let Some(ref mg) = self.magmoms
            && mg.len() != n
        {
            return Err(StrucioError::InvalidData(format!(
                "magmoms length {} does not match n_atoms ({})",
                mg.len(),
                n
            )));
        }
        if let Some(ref q) = self.charges
            && q.len() != n
        {
            return Err(StrucioError::InvalidData(format!(
                "charges length {} does not match n_atoms ({})",
                q.len(),
                n
            )));
        }
        if let Some(ref t) = self.tags
            && t.len() != n
        {
            return Err(StrucioError::InvalidData(format!(
                "tags length {} does not match n_atoms ({})",
                t.len(),
                n
            )));
        }
        if let Some(ref ms) = self.masses
            && ms.len() != n
        {
            return Err(StrucioError::InvalidData(format!(
                "masses length {} does not match n_atoms ({})",
                ms.len(),
                n
            )));
        }
        for (name, arr) in &self.arrays {
            let expected = n.checked_mul(arr.cols()).ok_or_else(|| {
                StrucioError::InvalidData(format!("array '{name}' dimensions overflow"))
            })?;
            if arr.cols() == 0 || arr.len() != expected {
                return Err(StrucioError::InvalidData(format!(
                    "array '{name}' length {} does not match n_atoms ({}) * cols ({})",
                    arr.len(),
                    n,
                    arr.cols()
                )));
            }
        }
        Ok(())
    }

    /// Merge per-atom constraints by basis (`fixed_all`, `FixCartesian`, `FixScaled`).
    fn merged_constraints(&self) -> (Vec<bool>, Vec<[bool; 3]>, Vec<[bool; 3]>) {
        let n = self.n_atoms();
        let mut fixed_all = vec![false; n];
        let mut cart_masks = vec![[false; 3]; n];
        let mut scaled_masks = vec![[false; 3]; n];

        for c in &self.constraints {
            match c {
                Constraint::FixAtoms { indices } => {
                    for &idx in indices {
                        let i = idx as usize;
                        if i < n {
                            fixed_all[i] = true;
                        }
                    }
                }
                Constraint::FixCartesian { index, mask } => {
                    let i = *index as usize;
                    if i < n {
                        for k in 0..3 {
                            cart_masks[i][k] |= mask[k];
                        }
                    }
                }
                Constraint::FixScaled { index, mask } => {
                    let i = *index as usize;
                    if i < n {
                        for k in 0..3 {
                            scaled_masks[i][k] |= mask[k];
                        }
                    }
                }
                Constraint::Unknown { .. } => {}
            }
        }
        (fixed_all, cart_masks, scaled_masks)
    }

    /// Sorted, deduplicated list of completely fixed atom indices (0-based).
    /// Merges same-basis partial constraints (`FixCartesian` with `FixCartesian`,
    /// `FixScaled` with `FixScaled`) before checking whether all three axes are fixed.
    pub fn fixed_indices(&self) -> Vec<usize> {
        fixed_indices_for_constraints(&self.constraints, self.n_atoms())
    }

    /// Maximum atomic force norm (eV/Å), optionally excluding completely fixed atoms.
    pub fn fmax(&self, exclude_fixed: bool) -> Option<f64> {
        let forces = self.forces.as_deref()?;
        if exclude_fixed {
            let fixed = self.fixed_indices();
            compute_fmax(forces, self.n_atoms(), &fixed)
        } else {
            compute_fmax(forces, self.n_atoms(), &[])
        }
    }

    /// Return the effective energy (`energy`, falling back to `free_energy`).
    pub fn effective_energy(&self) -> Option<f64> {
        self.energy.or(self.free_energy)
    }

    /// Check whether this frame shares the same topology (`n_atoms`, `numbers`, `pbc`) as `other`.
    pub fn same_topology(&self, other: &Frame) -> bool {
        self.numbers == other.numbers && self.pbc == other.pbc
    }

    /// Estimated heap size in bytes (for async pipeline backpressure accounting).
    pub fn approx_bytes(&self) -> usize {
        let n = self.n_atoms();
        let mut bytes = n * (4 + 24) + 128;
        if self.forces.is_some() {
            bytes += n * 24;
        }
        if self.velocities.is_some() {
            bytes += n * 24;
        }
        if self.momenta.is_some() {
            bytes += n * 24;
        }
        if self.magmoms.is_some() {
            bytes += n * 8;
        }
        if self.charges.is_some() {
            bytes += n * 8;
        }
        if self.tags.is_some() {
            bytes += n * 4;
        }
        if self.masses.is_some() {
            bytes += n * 8;
        }
        for c in &self.constraints {
            if let Constraint::FixAtoms { indices } = c {
                bytes += indices.len() * 4;
            }
        }
        bytes += self.arrays.values().map(|a| a.len() * 8).sum::<usize>();
        bytes
    }

    /// Build a per-atom fractional (POSCAR Selective Dynamics) mask (`true` = movable `T`, `false` = fixed `F`).
    /// Merges same-basis partial constraints before checking cross-basis representability.
    pub fn fractional_fix_mask(&self) -> Result<Option<Vec<[bool; 3]>>> {
        let n = self.n_atoms();
        let (fixed_all, cart_masks, scaled_masks) = self.merged_constraints();
        let mut has_any = false;
        let mut movable = vec![[true, true, true]; n];

        for i in 0..n {
            if fixed_all[i]
                || cart_masks[i] == [true, true, true]
                || scaled_masks[i] == [true, true, true]
            {
                movable[i] = [false, false, false];
                has_any = true;
                continue;
            }
            if cart_masks[i].iter().any(|&v| v) {
                return Err(StrucioError::InvalidData(format!(
                    "partial FixCartesian constraint on atom {i} cannot be represented in fractional POSCAR Selective Dynamics basis"
                )));
            }
            for k in 0..3 {
                if scaled_masks[i][k] {
                    movable[i][k] = false;
                    has_any = true;
                }
            }
        }
        Ok(if has_any { Some(movable) } else { None })
    }

    /// Build a per-atom Cartesian (`extxyz` `move_mask`) mask (`true` = movable `T`, `false` = fixed `F`).
    /// Merges same-basis partial constraints before checking cross-basis representability.
    pub fn cartesian_fix_mask(&self) -> Result<Option<Vec<[bool; 3]>>> {
        let n = self.n_atoms();
        let (fixed_all, cart_masks, scaled_masks) = self.merged_constraints();
        let mut has_any = false;
        let mut movable = vec![[true, true, true]; n];

        for i in 0..n {
            if fixed_all[i]
                || scaled_masks[i] == [true, true, true]
                || cart_masks[i] == [true, true, true]
            {
                movable[i] = [false, false, false];
                has_any = true;
                continue;
            }
            if scaled_masks[i].iter().any(|&v| v) {
                return Err(StrucioError::InvalidData(format!(
                    "partial FixScaled constraint on atom {i} cannot be represented in Cartesian extxyz move_mask basis"
                )));
            }
            for k in 0..3 {
                if cart_masks[i][k] {
                    movable[i][k] = false;
                    has_any = true;
                }
            }
        }
        Ok(if has_any { Some(movable) } else { None })
    }
}

/// Fixed-topology `f32` batch for fast streaming / ChemSSH preview transport (`CWB1`/`CWS1`).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameBatchF32 {
    pub count: usize,
    pub n_atoms: usize,
    /// Flat `(count, n_atoms, 3)` float32 positions.
    pub positions: Vec<f32>,
    /// Flat `(count, 3, 3)` float32 cells.
    pub cells: Vec<f32>,
    /// Optional flat `(count, n_atoms)` int32 tags.
    pub tags: Option<Vec<i32>>,
    /// Optional flat `(count, n_atoms)` uint8 fixed mask (1 = fixed, 0 = free).
    pub fixed_mask: Option<Vec<u8>>,
    /// Length `count`, NaN means absent/null.
    pub energy: Vec<f32>,
    /// Length `count`, NaN means absent/null.
    pub fmax: Vec<f32>,
    pub numbers: Vec<i32>,
    pub pbc: [bool; 3],
}

impl FrameBatchF32 {
    /// Convert a slice of fixed-topology `Frame`s into a compact `f32` batch.
    pub fn from_frames(frames: &[Frame]) -> Result<Self> {
        let count = frames.len();
        if count == 0 {
            return Ok(Self {
                count: 0,
                n_atoms: 0,
                positions: Vec::new(),
                cells: Vec::new(),
                tags: None,
                fixed_mask: None,
                energy: Vec::new(),
                fmax: Vec::new(),
                numbers: Vec::new(),
                pbc: [false, false, false],
            });
        }
        let first = &frames[0];
        first.validate()?;
        let n_atoms = first.n_atoms();
        for (i, frame) in frames.iter().enumerate().skip(1) {
            frame.validate()?;
            if !first.same_topology(frame) {
                return Err(StrucioError::InvalidData(format!(
                    "frame {i} topology does not match frame 0"
                )));
            }
        }
        let total_atoms = count.checked_mul(n_atoms).ok_or_else(|| {
            StrucioError::InvalidData("batch atom count overflow".to_string())
        })?;
        let total_pos = total_atoms.checked_mul(3).ok_or_else(|| {
            StrucioError::InvalidData("batch positions capacity overflow".to_string())
        })?;
        let total_cells = count.checked_mul(9).ok_or_else(|| {
            StrucioError::InvalidData("batch cells capacity overflow".to_string())
        })?;
        let mut positions = Vec::with_capacity(total_pos);
        let mut cells = Vec::with_capacity(total_cells);
        let mut energy = Vec::with_capacity(count);
        let mut fmax = Vec::with_capacity(count);
        let mut tags: Option<Vec<i32>> = None;
        let mut fixed_mask: Option<Vec<u8>> = None;

        for (slot, frame) in frames.iter().enumerate() {
            positions.extend(frame.positions.iter().map(|&v| v as f32));
            let cell = frame.cell.unwrap_or([0.0; 9]);
            cells.extend(cell.iter().map(|&v| v as f32));
            energy.push(
                frame
                    .effective_energy()
                    .map(|v| v as f32)
                    .unwrap_or(f32::NAN),
            );
            fmax.push(frame.fmax(true).map(|v| v as f32).unwrap_or(f32::NAN));

            if let Some(ref t) = frame.tags {
                let buf = tags.get_or_insert_with(|| vec![0i32; count * n_atoms]);
                let start = slot * n_atoms;
                buf[start..start + n_atoms].copy_from_slice(t);
            }
            let fixed = frame.fixed_indices();
            if !fixed.is_empty() {
                let buf = fixed_mask.get_or_insert_with(|| vec![0u8; count * n_atoms]);
                let start = slot * n_atoms;
                for idx in fixed {
                    buf[start + idx] = 1;
                }
            }
        }

        Ok(Self {
            count,
            n_atoms,
            positions,
            cells,
            tags,
            fixed_mask,
            energy,
            fmax,
            numbers: first.numbers.clone(),
            pbc: first.pbc,
        })
    }
}

/// Sorted, deduplicated list of completely fixed atom indices (0-based) for `constraints`.
/// Merges same-basis partial masks (`FixCartesian` with `FixCartesian`,
/// `FixScaled` with `FixScaled`) before checking whether all three axes are fixed.
pub fn fixed_indices_for_constraints(constraints: &[Constraint], n_atoms: usize) -> Vec<usize> {
    let mut fixed_all = vec![false; n_atoms];
    let mut cart_masks = vec![[false; 3]; n_atoms];
    let mut scaled_masks = vec![[false; 3]; n_atoms];

    for c in constraints {
        match c {
            Constraint::FixAtoms { indices } => {
                for &idx in indices {
                    let i = idx as usize;
                    if i < n_atoms {
                        fixed_all[i] = true;
                    }
                }
            }
            Constraint::FixCartesian { index, mask } => {
                let i = *index as usize;
                if i < n_atoms {
                    for k in 0..3 {
                        cart_masks[i][k] |= mask[k];
                    }
                }
            }
            Constraint::FixScaled { index, mask } => {
                let i = *index as usize;
                if i < n_atoms {
                    for k in 0..3 {
                        scaled_masks[i][k] |= mask[k];
                    }
                }
            }
            Constraint::Unknown { .. } => {}
        }
    }

    let mut out = Vec::new();
    for i in 0..n_atoms {
        if fixed_all[i]
            || cart_masks[i] == [true, true, true]
            || scaled_masks[i] == [true, true, true]
        {
            out.push(i);
        }
    }
    out
}

/// Volumetric grid payload for `CUBE` / `CHGCAR` / `LOCPOT` / `ELFCAR` (Phase 3).
#[derive(Debug, Clone, PartialEq)]
pub struct Volume {
    pub frame: Frame,
    pub shape: [usize; 3],
    pub origin: [f64; 3],
    pub grid_vectors: [f64; 9],
    pub data: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_same_basis_partial_constraints_fix_atom() {
        let mut frame = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        frame.constraints = vec![
            Constraint::FixCartesian {
                index: 0,
                mask: [true, false, false],
            },
            Constraint::FixCartesian {
                index: 0,
                mask: [false, true, true],
            },
        ];
        assert_eq!(frame.fixed_indices(), vec![0]);
        assert_eq!(
            frame.fractional_fix_mask().unwrap(),
            Some(vec![[false, false, false]])
        );

        // Fully fixed in one basis plus redundant partial constraint in the other basis.
        let mut mixed = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        mixed.constraints = vec![
            Constraint::FixScaled {
                index: 0,
                mask: [true, true, true],
            },
            Constraint::FixCartesian {
                index: 0,
                mask: [true, false, false],
            },
        ];
        assert_eq!(mixed.fixed_indices(), vec![0]);
        assert_eq!(
            mixed.fractional_fix_mask().unwrap(),
            Some(vec![[false, false, false]])
        );
        assert_eq!(
            mixed.cartesian_fix_mask().unwrap(),
            Some(vec![[false, false, false]])
        );
    }

    #[test]
    fn batch_validates_frame_zero_and_rejects_bad_atomic_number() {
        let mut bad = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        bad.tags = Some(vec![1, 2]);
        assert!(FrameBatchF32::from_frames(&[bad]).is_err());

        assert!(Frame::new(vec![200], vec![0.0, 0.0, 0.0]).is_err());
    }
}
