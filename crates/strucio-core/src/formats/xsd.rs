//! Materials Studio `.xsd` / `.xtd` XML structure reader and writer.
//!
//! Preserves full `FixAtoms` / `CompleteRestriction` fixed-atom constraints (including
//! `ci(N):count+start` compressed ID lists), `Charge` (`xsd_charge`), `FormalSpin`
//! (`xsd_spin`), and ISO-8859-1 (`latin-1`) files. Supports standalone periodic
//! (`<SymmetrySystem>` / `<IdentityMapping>`) and non-periodic (`<Molecule>`) export,
//! plus template-based coordinate updates.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, Event};
use quick_xml::{Reader as XmlReader, Writer as XmlWriter};

use crate::elements::{number_for_bytes, symbol_for_number};
use crate::error::{Result, StrucioError};
use crate::formats::extxyz::parse_f64_bytes;
use crate::metrics::{cartesian_to_fractional, fractional_to_cartesian, inv3};
use crate::model::{ArrayData, Constraint, FormatKind, Frame, MetaValue};

const XSD_PROPERTIES: &[(&str, &str, &str)] = &[
    ("ClassicalEnergyHolder", "AngleEnergy", "Double"),
    ("ClassicalEnergyHolder", "BendBendEnergy", "Double"),
    ("ClassicalEnergyHolder", "BendTorsionBendEnergy", "Double"),
    ("ClassicalEnergyHolder", "BondEnergy", "Double"),
    ("Atom", "EFGAsymmetry", "Double"),
    ("Atom", "EFGQuadrupolarCoupling", "Double"),
    ("ClassicalEnergyHolder", "ElectrostaticEnergy", "Double"),
    ("GrowthFace", "FaceMillerIndex", "MillerIndex"),
    ("GrowthFace", "FacetTransparency", "Float"),
    ("Bondable", "Force", "CoDirection"),
    ("ClassicalEnergyHolder", "HydrogenBondEnergy", "Double"),
    ("Bondable", "ImportOrder", "UnsignedInteger"),
    ("ClassicalEnergyHolder", "InversionEnergy", "Double"),
    ("Atom", "IsBackboneAtom", "Boolean"),
    ("Atom", "IsChiralCenter", "Boolean"),
    ("Atom", "IsOutOfPlane", "Boolean"),
    ("BestFitLineMonitor", "LineExtentPadding", "Double"),
    ("Linkage", "LinkageGroupName", "String"),
    ("PropertyList", "ListIdentifier", "String"),
    ("Atom", "NMRShielding", "Double"),
    ("ClassicalEnergyHolder", "NonBondEnergy", "Double"),
    ("Bondable", "NormalMode", "Direction"),
    ("Bondable", "NormalModeFrequency", "Double"),
    ("Bondable", "OrbitalCutoffRadius", "Double"),
    ("BestFitPlaneMonitor", "PlaneExtentPadding", "Double"),
    ("ClassicalEnergyHolder", "PotentialEnergy", "Double"),
    ("ScalarFieldBase", "QuantizationValue", "Double"),
    ("ClassicalEnergyHolder", "RestraintEnergy", "Double"),
    ("ClassicalEnergyHolder", "SeparatedStretchStretchEnergy", "Double"),
    ("Trajectory", "SimulationStep", "Integer"),
    ("ClassicalEnergyHolder", "StretchBendStretchEnergy", "Double"),
    ("ClassicalEnergyHolder", "StretchStretchEnergy", "Double"),
    ("ClassicalEnergyHolder", "StretchTorsionStretchEnergy", "Double"),
    ("ClassicalEnergyHolder", "TorsionBendBendEnergy", "Double"),
    ("ClassicalEnergyHolder", "TorsionEnergy", "Double"),
    ("ClassicalEnergyHolder", "TorsionStretchEnergy", "Double"),
    ("ClassicalEnergyHolder", "ValenceCrossTermEnergy", "Double"),
    ("ClassicalEnergyHolder", "ValenceDiagonalEnergy", "Double"),
    ("ClassicalEnergyHolder", "VanDerWaalsEnergy", "Double"),
    ("SymmetrySystem", "_Stress", "Matrix"),
];

/// Single-frame reader for Materials Studio `.xsd` / `.xtd` files.
#[derive(Debug, Clone)]
pub struct XsdReader {
    path: PathBuf,
    frame: Frame,
}

impl XsdReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path).map_err(|e| StrucioError::io(&path, e))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)
            .map_err(|e| StrucioError::io(&path, e))?;
        let frame = parse_bytes(&bytes)?;
        Ok(Self { path, frame })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn format(&self) -> FormatKind {
        FormatKind::Xsd
    }

    pub fn len(&self) -> usize {
        1
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn read_frame(&self, index: usize) -> Result<Frame> {
        if index != 0 {
            return Err(StrucioError::IndexOutOfBounds { index: index as i64, len: 1 });
        }
        Ok(self.frame.clone())
    }

    pub fn read_frames(&self) -> Result<Vec<Frame>> {
        Ok(vec![self.frame.clone()])
    }
}

/// Decode XML bytes as UTF-8, falling back to ISO-8859-1 (`latin-1`) when needed.
fn decode_xsd_bytes(data: &[u8]) -> std::borrow::Cow<'_, str> {
    match std::str::from_utf8(data) {
        Ok(s) => std::borrow::Cow::Borrowed(s),
        Err(_) => {
            let s: String = data.iter().map(|&b| b as char).collect();
            std::borrow::Cow::Owned(s)
        }
    }
}

/// Expand Materials Studio `ci(N):count+start,id,...` object ID lists.
///
/// For example, `ci(54):3+4,10` yields `[4, 5, 6, 10]`.
fn expand_object_ids(text: &str) -> Result<Vec<u64>> {
    let body = text.split_once(':').map(|(_, r)| r).unwrap_or(text);
    let mut ids = Vec::new();
    for raw_tok in body.split(',') {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((count_s, start_s)) = tok.split_once('+') {
            let count: usize = count_s.trim().parse().map_err(|_| {
                StrucioError::parse("xsd", "RestrictsObjects", format!("invalid range count '{tok}'"))
            })?;
            let start: u64 = start_s.trim().parse().map_err(|_| {
                StrucioError::parse("xsd", "RestrictsObjects", format!("invalid range start '{tok}'"))
            })?;
            if count > 1_000_000 {
                return Err(StrucioError::parse(
                    "xsd",
                    "RestrictsObjects",
                    format!("range count too large: {count}"),
                ));
            }
            for offset in 0..count {
                let id = start.checked_add(offset as u64).ok_or_else(|| {
                    StrucioError::parse("xsd", "RestrictsObjects", "object ID overflow")
                })?;
                ids.push(id);
            }
        } else {
            let id: u64 = tok.parse().map_err(|_| {
                StrucioError::parse("xsd", "RestrictsObjects", format!("invalid object ID '{tok}'"))
            })?;
            ids.push(id);
        }
    }
    Ok(ids)
}

#[inline]
fn is_fully_fixed_props(props: &str) -> bool {
    let bytes = props.as_bytes();
    bytes.contains(&b'X') && bytes.contains(&b'Y') && bytes.contains(&b'Z')
}

fn parse_vec3(raw: &str, attr_name: &str) -> Result<[f64; 3]> {
    let mut vals = [0.0_f64; 3];
    let mut count = 0usize;
    for part in raw.split(',') {
        if count >= 3 {
            return Err(StrucioError::parse(
                "xsd",
                attr_name,
                format!("expected 3 comma-separated floats, got '{raw}'"),
            ));
        }
        let trimmed = part.trim();
        let v = parse_f64_bytes(trimmed.as_bytes()).ok_or_else(|| {
            StrucioError::parse("xsd", attr_name, format!("invalid float '{trimmed}'"))
        })?;
        if !v.is_finite() {
            return Err(StrucioError::parse(
                "xsd",
                attr_name,
                format!("non-finite float in '{raw}'"),
            ));
        }
        vals[count] = v;
        count += 1;
    }
    if count != 3 {
        return Err(StrucioError::parse(
            "xsd",
            attr_name,
            format!("expected 3 comma-separated floats, got '{raw}'"),
        ));
    }
    Ok(vals)
}

fn parse_element_symbol(components: &str) -> Result<i32> {
    let letters: String = components
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return Err(StrucioError::parse(
            "xsd",
            "Components",
            format!("empty element symbol from '{components}'"),
        ));
    }
    // Normalize case like `FE` -> `Fe`, `o` -> `O`.
    let mut chars = letters.chars();
    let mut norm = String::with_capacity(letters.len());
    if let Some(first) = chars.next() {
        norm.push(first.to_ascii_uppercase());
        for c in chars {
            norm.push(c.to_ascii_lowercase());
        }
    }
    number_for_bytes(norm.as_bytes()).ok_or_else(|| {
        StrucioError::parse(
            "xsd",
            "Components",
            format!("unknown element symbol '{components}'"),
        )
    })
}

fn attr_map(e: &BytesStart<'_>) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    for attr in e.attributes() {
        let attr = attr.map_err(|err| {
            StrucioError::parse("xsd", "xml", format!("malformed XML attribute: {err}"))
        })?;
        let key = attr.key.as_ref().to_string();
        let val = attr
            .normalized_value(quick_xml::XmlVersion::Explicit1_0)
            .map_err(|err| {
                StrucioError::parse("xsd", "xml", format!("invalid attribute value: {err}"))
            })?
            .into_owned();
        map.insert(key, val);
    }
    Ok(map)
}

#[derive(Default)]
struct RawSystem {
    atoms: Vec<(Option<u64>, i32, [f64; 3], bool, Option<f64>, Option<f64>)>,
    cell: Option<[f64; 9]>,
    restricted_ids: HashSet<u64>,
    has_charge: bool,
    has_spin: bool,
    name: Option<String>,
}

/// Parse a Materials Studio `.xsd` / `.xtd` document from bytes.
pub fn parse_bytes(data: &[u8]) -> Result<Frame> {
    let text = decode_xsd_bytes(data);
    let mut reader = XmlReader::from_str(&text);
    reader.config_mut().trim_text(true);

    let mut stack: Vec<String> = Vec::new();
    let mut identity_system: Option<RawSystem> = None;
    let mut molecule_system: Option<RawSystem> = None;
    let mut symm_name: Option<String> = None;
    let mut buf = Vec::new();

    let mut process_element = |tag: &str, e: &BytesStart<'_>, parent_tag: Option<&str>| -> Result<()> {
        if tag == "SymmetrySystem" && symm_name.is_none() {
            let attrs = attr_map(e)?;
            if let Some(n) = attrs.get("Name").filter(|s| !s.is_empty()) {
                symm_name = Some(n.clone());
            }
        }
        if tag == "IdentityMapping" && identity_system.is_none() {
            identity_system = Some(RawSystem::default());
            return Ok(());
        }
        if tag == "Molecule" && molecule_system.is_none() {
            let attrs = attr_map(e)?;
            let mut sys = RawSystem::default();
            if let Some(n) = attrs.get("Name").filter(|s| !s.is_empty()) {
                sys.name = Some(n.clone());
            }
            molecule_system = Some(sys);
            return Ok(());
        }

        // Only collect direct children of `IdentityMapping` (preferred) or `Molecule`,
        // skipping mirror atoms inside `ImageMapping`.
        let target: Option<&mut RawSystem> = match parent_tag {
            Some("IdentityMapping") => identity_system.as_mut(),
            Some("Molecule") => molecule_system.as_mut(),
            _ => None,
        };
        let Some(sys) = target else {
            return Ok(());
        };

        match tag {
            "Atom3d" => {
                let attrs = attr_map(e)?;
                let comp = attrs.get("Components").ok_or_else(|| {
                    StrucioError::parse("xsd", "Atom3d", "missing Components attribute")
                })?;
                let z = parse_element_symbol(comp)?;
                let coord = match attrs.get("XYZ") {
                    Some(xyz) if !xyz.trim().is_empty() => parse_vec3(xyz, "XYZ")?,
                    _ => [0.0, 0.0, 0.0],
                };
                let id = match attrs.get("ID") {
                    Some(s) if !s.trim().is_empty() => Some(s.trim().parse::<u64>().map_err(|_| {
                        StrucioError::parse("xsd", "Atom3d", format!("invalid ID '{s}'"))
                    })?),
                    _ => None,
                };
                let self_fixed = attrs
                    .get("RestrictedProperties")
                    .map(|p| is_fully_fixed_props(p))
                    .unwrap_or(false);
                let charge = match attrs.get("Charge") {
                    Some(s) if !s.trim().is_empty() => {
                        let v = parse_f64_bytes(s.trim().as_bytes()).ok_or_else(|| {
                            StrucioError::parse("xsd", "Charge", format!("invalid float '{s}'"))
                        })?;
                        if !v.is_finite() {
                            return Err(StrucioError::parse("xsd", "Charge", "non-finite Charge"));
                        }
                        sys.has_charge = true;
                        Some(v)
                    }
                    _ => None,
                };
                let spin = match attrs.get("FormalSpin") {
                    Some(s) if !s.trim().is_empty() => {
                        let v = parse_f64_bytes(s.trim().as_bytes()).ok_or_else(|| {
                            StrucioError::parse("xsd", "FormalSpin", format!("invalid float '{s}'"))
                        })?;
                        if !v.is_finite() {
                            return Err(StrucioError::parse(
                                "xsd",
                                "FormalSpin",
                                "non-finite FormalSpin",
                            ));
                        }
                        sys.has_spin = true;
                        Some(v)
                    }
                    _ => None,
                };
                sys.atoms.push((id, z, coord, self_fixed, charge, spin));
            }
            "SpaceGroup" => {
                let attrs = attr_map(e)?;
                let a = parse_vec3(
                    attrs.get("AVector").ok_or_else(|| {
                        StrucioError::parse("xsd", "SpaceGroup", "missing AVector")
                    })?,
                    "AVector",
                )?;
                let b = parse_vec3(
                    attrs.get("BVector").ok_or_else(|| {
                        StrucioError::parse("xsd", "SpaceGroup", "missing BVector")
                    })?,
                    "BVector",
                )?;
                let c = parse_vec3(
                    attrs.get("CVector").ok_or_else(|| {
                        StrucioError::parse("xsd", "SpaceGroup", "missing CVector")
                    })?,
                    "CVector",
                )?;
                sys.cell = Some([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
            }
            "CompleteRestriction" | "Restriction" => {
                let attrs = attr_map(e)?;
                let obj_str = attrs.get("RestrictsObjects").map(String::as_str).unwrap_or("");
                let prop_str = attrs
                    .get("RestrictsProperties")
                    .map(String::as_str)
                    .unwrap_or("");
                let ids = expand_object_ids(obj_str)?;
                let props: Vec<&str> = prop_str.split(',').collect();
                // Strictly pair per-object properties so unfixed atoms are never falsely marked fixed.
                for (oid, prop) in ids.into_iter().zip(props.into_iter()) {
                    if is_fully_fixed_props(prop) {
                        sys.restricted_ids.insert(oid);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    };

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let tag = e.name().as_ref().to_string();
                let parent = stack.last().map(String::as_str);
                process_element(&tag, &e, parent)?;
                stack.push(tag);
            }
            Ok(Event::Empty(e)) => {
                let tag = e.name().as_ref().to_string();
                let parent = stack.last().map(String::as_str);
                process_element(&tag, &e, parent)?;
            }
            Ok(Event::End(_)) => {
                stack.pop();
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(StrucioError::parse(
                    "xsd",
                    "xml",
                    format!("XML parse error: {err}"),
                ));
            }
            _ => {}
        }
        buf.clear();
    }

    let sys = identity_system
        .filter(|s| !s.atoms.is_empty())
        .or(molecule_system)
        .ok_or_else(|| StrucioError::parse("xsd", "0", "no real Atom3d found"))?;

    if sys.atoms.is_empty() {
        return Err(StrucioError::parse("xsd", "0", "no real Atom3d found"));
    }

    let n = sys.atoms.len();
    let mut numbers = Vec::with_capacity(n);
    let mut raw_coords = Vec::with_capacity(n * 3);
    let mut fixed_indices = Vec::new();
    let mut xsd_charge = Vec::with_capacity(n);
    let mut xsd_spin = Vec::with_capacity(n);

    for (idx, (id, z, coord, self_fixed, charge, spin)) in sys.atoms.into_iter().enumerate() {
        numbers.push(z);
        raw_coords.extend_from_slice(&coord);
        let in_restriction = id
            .map(|oid| sys.restricted_ids.contains(&oid))
            .unwrap_or(false);
        if self_fixed || in_restriction {
            fixed_indices.push(idx as u32);
        }
        xsd_charge.push(charge.unwrap_or(0.0));
        xsd_spin.push(spin.unwrap_or(0.0));
    }

    let (positions, cell, pbc) = if let Some(c) = sys.cell {
        if inv3(&c).is_none() {
            return Err(StrucioError::parse(
                "xsd",
                "SpaceGroup",
                "singular or zero-volume unit cell",
            ));
        }
        let cart = fractional_to_cartesian(&raw_coords, &c);
        (cart, Some(c), [true, true, true])
    } else {
        (raw_coords, None, [false, false, false])
    };

    let mut frame = Frame::new(numbers, positions)?;
    frame.cell = cell;
    frame.pbc = pbc;
    if !fixed_indices.is_empty() {
        frame.constraints.push(Constraint::FixAtoms {
            indices: fixed_indices,
        });
    }
    if sys.has_charge {
        frame.charges = Some(xsd_charge.clone());
    }
    if sys.has_spin {
        frame.magmoms = Some(xsd_spin.clone());
    }
    frame.arrays.insert(
        "xsd_charge".to_string(),
        ArrayData::F64 {
            cols: 1,
            data: xsd_charge,
        },
    );
    frame.arrays.insert(
        "xsd_spin".to_string(),
        ArrayData::F64 {
            cols: 1,
            data: xsd_spin,
        },
    );
    if let Some(name) = symm_name.or(sys.name) {
        frame.info.insert("xsd_name".to_string(), MetaValue::String(name));
    }
    frame.validate()?;
    Ok(frame)
}

fn resolve_full_fixed_mask(frame: &Frame) -> Result<Vec<bool>> {
    let n = frame.n_atoms();
    let mut fixed = vec![false; n];
    let mut cart_masks: BTreeMap<u32, [bool; 3]> = BTreeMap::new();
    let mut scaled_masks: BTreeMap<u32, [bool; 3]> = BTreeMap::new();

    for c in &frame.constraints {
        match c {
            Constraint::FixAtoms { indices } => {
                for &idx in indices {
                    let i = idx as usize;
                    if i >= n {
                        return Err(StrucioError::InvalidData(format!(
                            "FixAtoms index {i} out of bounds for {n} atoms"
                        )));
                    }
                    fixed[i] = true;
                }
            }
            Constraint::FixCartesian { index, mask } => {
                let i = *index as usize;
                if i >= n {
                    return Err(StrucioError::InvalidData(format!(
                        "FixCartesian index {i} out of bounds for {n} atoms"
                    )));
                }
                let entry = cart_masks.entry(*index).or_insert([false; 3]);
                for k in 0..3 {
                    entry[k] |= mask[k];
                }
            }
            Constraint::FixScaled { index, mask } => {
                let i = *index as usize;
                if i >= n {
                    return Err(StrucioError::InvalidData(format!(
                        "FixScaled index {i} out of bounds for {n} atoms"
                    )));
                }
                let entry = scaled_masks.entry(*index).or_insert([false; 3]);
                for k in 0..3 {
                    entry[k] |= mask[k];
                }
            }
            Constraint::Unknown { .. } => {
                return Err(StrucioError::InvalidData(
                    "unsupported XSD constraint: only FixAtoms / full 3-axis fixation is supported"
                        .to_string(),
                ));
            }
        }
    }

    for (idx, mask) in cart_masks {
        let i = idx as usize;
        if mask == [true, true, true] {
            fixed[i] = true;
        } else if !fixed[i] {
            return Err(StrucioError::InvalidData(format!(
                "unsupported partial FixCartesian constraint on atom {i} for XSD export"
            )));
        }
    }
    for (idx, mask) in scaled_masks {
        let i = idx as usize;
        if mask == [true, true, true] {
            fixed[i] = true;
        } else if !fixed[i] {
            return Err(StrucioError::InvalidData(format!(
                "unsupported partial FixScaled constraint on atom {i} for XSD export"
            )));
        }
    }

    Ok(fixed)
}

fn per_atom_scalar(frame: &Frame, array_key: &str, fallback: Option<&[f64]>) -> Result<Vec<f64>> {
    let n = frame.n_atoms();
    let vals = if let Some(ArrayData::F64 { cols, data }) = frame.arrays.get(array_key) {
        if *cols != 1 || data.len() != n {
            return Err(StrucioError::InvalidData(format!(
                "XSD array '{array_key}' must have length {n} (cols=1)"
            )));
        }
        data.clone()
    } else if let Some(fb) = fallback {
        if fb.len() != n {
            return Err(StrucioError::InvalidData(format!(
                "XSD per-atom quantity length {} != {n}",
                fb.len()
            )));
        }
        fb.to_vec()
    } else {
        vec![0.0; n]
    };
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(StrucioError::InvalidData(format!(
            "XSD '{array_key}' contains non-finite value"
        )));
    }
    Ok(vals)
}

fn fmt_vec3(v: &[f64]) -> String {
    format!("{:.16},{:.16},{:.16}", v[0], v[1], v[2])
}

fn fmt_compact_float(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    let s = format!("{v:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn write_basic_properties(w: &mut XmlWriter<&mut Vec<u8>>) -> Result<()> {
    for &(defined_on, name, typ) in XSD_PROPERTIES {
        let mut el = BytesStart::new("Property");
        el.push_attribute(("DefinedOn", defined_on));
        el.push_attribute(("Name", name));
        el.push_attribute(("Type", typ));
        w.write_event(Event::Empty(el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
    }
    Ok(())
}

/// Format a `Frame` as a Materials Studio `.xsd` document into `out`.
pub fn format_frame_into(frame: &Frame, out: &mut Vec<u8>) -> Result<()> {
    format_frame_with_meta_into(frame, None, None, None, out)
}

/// Format a `Frame` as a Materials Studio `.xsd` document with optional `E/F/M` system name metadata.
pub fn format_frame_with_meta_into(
    frame: &Frame,
    energy_override: Option<f64>,
    fmax_override: Option<f64>,
    mag_override: Option<f64>,
    out: &mut Vec<u8>,
) -> Result<()> {
    frame.validate()?;
    let n = frame.n_atoms();
    if n == 0 {
        return Err(StrucioError::InvalidData(
            "XSD export requires at least 1 atom".to_string(),
        ));
    }
    if frame.positions.iter().any(|v| !v.is_finite()) {
        return Err(StrucioError::InvalidData(
            "XSD coordinates must be finite".to_string(),
        ));
    }

    let all_pbc = frame.pbc.iter().all(|&b| b);
    let any_pbc = frame.pbc.iter().any(|&b| b);
    if any_pbc && !all_pbc {
        return Err(StrucioError::InvalidData(
            "XSD does not support partial periodicity; set all pbc true or all false".to_string(),
        ));
    }
    let periodic = all_pbc;
    let cell = if periodic {
        let c = frame.cell.ok_or_else(|| {
            StrucioError::InvalidData("periodic XSD export requires a 3x3 unit cell".to_string())
        })?;
        if inv3(&c).is_none() {
            return Err(StrucioError::InvalidData(
                "periodic XSD export requires an invertible 3x3 unit cell".to_string(),
            ));
        }
        Some(c)
    } else {
        None
    };

    let fixed = resolve_full_fixed_mask(frame)?;
    let fixed_ids: Vec<usize> = fixed
        .iter()
        .enumerate()
        .filter_map(|(i, &is_f)| if is_f { Some(i) } else { None })
        .collect();
    let charges = per_atom_scalar(frame, "xsd_charge", frame.charges.as_deref())?;
    let spins = per_atom_scalar(frame, "xsd_spin", frame.magmoms.as_deref())?;

    let symbols: Vec<&'static str> = frame
        .numbers
        .iter()
        .map(|&z| {
            let uz = i32::from(
                u8::try_from(z).map_err(|_| {
                    StrucioError::InvalidData(format!("invalid atomic number {z} for XSD"))
                })?,
            );
            Ok(symbol_for_number(uz))
        })
        .collect::<Result<Vec<_>>>()?;

    let sys_name = if energy_override.is_some()
        || fmax_override.is_some()
        || mag_override.is_some()
        || frame.energy.is_some()
    {
        let e = energy_override.or(frame.energy).unwrap_or(0.0);
        let fm = fmax_override.or_else(|| frame.fmax(true)).unwrap_or(0.0);
        let m = mag_override.unwrap_or(0.0);
        format!("E:{e:.3} F:{fm:.3} M:{m:.2}")
    } else if let Some(MetaValue::String(s)) = frame.info.get("xsd_name") {
        s.clone()
    } else {
        "SymmSys".to_string()
    };

    let mut w = XmlWriter::new_with_indent(&mut *out, b'\t', 1);
    w.write_event(Event::Decl(BytesDecl::new("1.0", Some("utf-8"), None)))
        .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

    let mut xsd_el = BytesStart::new("XSD");
    xsd_el.push_attribute(("Version", "6.0"));
    w.write_event(Event::Start(xsd_el))
        .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

    let mut atr_el = BytesStart::new("AtomisticTreeRoot");
    atr_el.push_attribute(("ID", "1"));
    atr_el.push_attribute(("NumProperties", XSD_PROPERTIES.len().to_string().as_str()));
    atr_el.push_attribute(("NumChildren", "1"));
    w.write_event(Event::Start(atr_el))
        .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

    write_basic_properties(&mut w)?;

    if let Some(c) = cell {
        let frac = cartesian_to_fractional(&frame.positions, &c).ok_or_else(|| {
            StrucioError::InvalidData("singular unit cell in XSD export".to_string())
        })?;
        let sg_id = n + 4;
        let ms_id = n + 5;
        let mf_id = n + 6;
        let im_id = n + 7;
        let rl_id = n + 8;
        let res_id = n + 9;
        let has_res = !fixed_ids.is_empty();

        let mut children_ids: Vec<String> = (4..=n + 3).map(|id| id.to_string()).collect();
        children_ids.push(sg_id.to_string());
        let mut mapped_ids: Vec<String> = (4..=n + 3).map(|id| id.to_string()).collect();
        if has_res {
            children_ids.push(res_id.to_string());
            mapped_ids.push(res_id.to_string());
        }

        let mut sym_el = BytesStart::new("SymmetrySystem");
        sym_el.push_attribute(("ID", "2"));
        sym_el.push_attribute(("Mapping", "3"));
        sym_el.push_attribute(("Children", children_ids.join(",").as_str()));
        sym_el.push_attribute(("Normalized", "1"));
        sym_el.push_attribute(("Name", sys_name.as_str()));
        sym_el.push_attribute(("UserID", (n + 18).to_string().as_str()));
        sym_el.push_attribute(("XYZ", "0.00000000000000,0.00000000000000,0.000000000000000"));
        sym_el.push_attribute(("OverspecificationTolerance", "0.05"));
        sym_el.push_attribute(("PeriodicDisplayType", "Original"));
        w.write_event(Event::Start(sym_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        let mut ms_el = BytesStart::new("MappingSet");
        ms_el.push_attribute(("ID", ms_id.to_string().as_str()));
        ms_el.push_attribute(("SymmetryDefinition", sg_id.to_string().as_str()));
        ms_el.push_attribute(("ActiveSystem", "2"));
        ms_el.push_attribute(("NumFamilies", "1"));
        ms_el.push_attribute(("OwnsTotalConstraintMapping", "1"));
        ms_el.push_attribute(("TotalConstraintMapping", "3"));
        w.write_event(Event::Start(ms_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        let mut mf_el = BytesStart::new("MappingFamily");
        mf_el.push_attribute(("ID", mf_id.to_string().as_str()));
        mf_el.push_attribute(("NumImageMappings", "0"));
        w.write_event(Event::Start(mf_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        let num_images = mapped_ids.len();
        let mut im_el = BytesStart::new("IdentityMapping");
        im_el.push_attribute(("ID", im_id.to_string().as_str()));
        im_el.push_attribute(("Element", "1,0,0,0,0,1,0,0,0,0,1,0"));
        im_el.push_attribute(("Constraint", "1,0,0,0,0,1,0,0,0,0,1,0"));
        im_el.push_attribute(("MappedObjects", mapped_ids.join(",").as_str()));
        im_el.push_attribute(("DefectObjects", format!("{sg_id},{rl_id}").as_str()));
        im_el.push_attribute(("NumImages", num_images.to_string().as_str()));
        im_el.push_attribute(("NumDefects", "2"));
        w.write_event(Event::Start(im_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        for i in 0..n {
            let sym = symbols[i];
            let display = if matches!(sym, "C" | "H" | "O" | "S" | "N") {
                "Ball and Stick"
            } else {
                "CPK"
            };
            let id_s = (i + 4).to_string();
            let map_s = im_id.to_string();
            let name_s = format!("{sym}{}", i + 1);
            let uid_s = (i + 1).to_string();
            let xyz_s = fmt_vec3(&frac[i * 3..i * 3 + 3]);
            let chg_s = fmt_compact_float(charges[i]);
            let spn_s = fmt_compact_float(spins[i]);
            let res_s = res_id.to_string();

            let mut a_el = BytesStart::new("Atom3d");
            a_el.push_attribute(("ID", id_s.as_str()));
            a_el.push_attribute(("Mapping", map_s.as_str()));
            a_el.push_attribute(("Parent", "2"));
            a_el.push_attribute(("Name", name_s.as_str()));
            a_el.push_attribute(("UserID", uid_s.as_str()));
            a_el.push_attribute(("DisplayStyle", display));
            a_el.push_attribute(("Components", sym));
            a_el.push_attribute(("XYZ", xyz_s.as_str()));
            a_el.push_attribute(("Charge", chg_s.as_str()));
            a_el.push_attribute(("FormalSpin", spn_s.as_str()));
            if fixed[i] {
                a_el.push_attribute(("RestrictedBy", res_s.as_str()));
                a_el.push_attribute(("RestrictedProperties", "FractionalXYZ"));
            }
            w.write_event(Event::Empty(a_el))
                .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
        }

        let mut sg_el = BytesStart::new("SpaceGroup");
        sg_el.push_attribute(("ID", sg_id.to_string().as_str()));
        sg_el.push_attribute(("Parent", "2"));
        sg_el.push_attribute(("Children", rl_id.to_string().as_str()));
        sg_el.push_attribute(("DisplayStyle", "Solid"));
        sg_el.push_attribute(("XYZ", "0.00,0.00,0.00"));
        sg_el.push_attribute(("Color", "0,0,0,0"));
        sg_el.push_attribute(("AVector", fmt_vec3(&c[0..3]).as_str()));
        sg_el.push_attribute(("BVector", fmt_vec3(&c[3..6]).as_str()));
        sg_el.push_attribute(("CVector", fmt_vec3(&c[6..9]).as_str()));
        sg_el.push_attribute(("OrientationBase", "C along Z, B in YZ plane"));
        sg_el.push_attribute(("Centering", "3D Primitive-Centered"));
        sg_el.push_attribute(("Lattice", "3D Triclinic"));
        sg_el.push_attribute(("GroupName", "GroupName"));
        sg_el.push_attribute(("Operators", "1,0,0,0,0,1,0,0,0,0,1,0"));
        sg_el.push_attribute(("DisplayRange", "0,1,0,1,0,1"));
        sg_el.push_attribute(("LineThickness", "2"));
        sg_el.push_attribute(("CylinderRadius", "0.2"));
        sg_el.push_attribute(("LabelAxes", "1"));
        sg_el.push_attribute(("ActiveSystem", "2"));
        sg_el.push_attribute(("ITNumber", "1"));
        sg_el.push_attribute(("LongName", "P 1"));
        sg_el.push_attribute(("Qualifier", "Origin-1"));
        sg_el.push_attribute(("SchoenfliesName", "C1-1"));
        sg_el.push_attribute(("System", "Triclinic"));
        sg_el.push_attribute(("Class", "1"));
        w.write_event(Event::Empty(sg_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        let mut rl_el = BytesStart::new("ReciprocalLattice3D");
        rl_el.push_attribute(("ID", rl_id.to_string().as_str()));
        rl_el.push_attribute(("Parent", sg_id.to_string().as_str()));
        w.write_event(Event::Empty(rl_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        if has_res {
            let r_objs: Vec<String> = fixed_ids.iter().map(|&i| (i + 4).to_string()).collect();
            let r_props = vec!["FractionalXYZ"; fixed_ids.len()];
            let mut r_el = BytesStart::new("CompleteRestriction");
            r_el.push_attribute(("ID", res_id.to_string().as_str()));
            r_el.push_attribute(("Mapping", im_id.to_string().as_str()));
            r_el.push_attribute(("Parent", "2"));
            r_el.push_attribute(("RestrictsObjects", r_objs.join(",").as_str()));
            r_el.push_attribute(("RestrictsProperties", r_props.join(",").as_str()));
            w.write_event(Event::Empty(r_el))
                .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
        }

        w.write_event(Event::End(BytesEnd::new("IdentityMapping")))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        let mut rep_el = BytesStart::new("MappingRepairs");
        rep_el.push_attribute(("NumRepairs", "0"));
        w.write_event(Event::Empty(rep_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        w.write_event(Event::End(BytesEnd::new("MappingFamily")))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        let mut inf_el = BytesStart::new("InfiniteMapping");
        inf_el.push_attribute(("ID", "3"));
        inf_el.push_attribute(("Element", "1,0,0,0,0,1,0,0,0,0,1,0"));
        inf_el.push_attribute(("MappedObjects", "2"));
        w.write_event(Event::Empty(inf_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        w.write_event(Event::End(BytesEnd::new("MappingSet")))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
        w.write_event(Event::End(BytesEnd::new("SymmetrySystem")))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
    } else {
        let mut mol_el = BytesStart::new("Molecule");
        mol_el.push_attribute(("ID", "2"));
        mol_el.push_attribute(("NumChildren", n.to_string().as_str()));
        mol_el.push_attribute(("Name", sys_name.as_str()));
        w.write_event(Event::Start(mol_el))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

        for i in 0..n {
            let sym = symbols[i];
            let display = if matches!(sym, "C" | "H" | "O" | "S" | "N") {
                "Ball and Stick"
            } else {
                "CPK"
            };
            let id_s = (i + 3).to_string();
            let name_s = format!("{sym}{}", i + 1);
            let uid_s = (i + 1).to_string();
            let xyz_s = fmt_vec3(&frame.positions[i * 3..i * 3 + 3]);
            let chg_s = fmt_compact_float(charges[i]);
            let spn_s = fmt_compact_float(spins[i]);

            let mut a_el = BytesStart::new("Atom3d");
            a_el.push_attribute(("ID", id_s.as_str()));
            a_el.push_attribute(("Name", name_s.as_str()));
            a_el.push_attribute(("UserID", uid_s.as_str()));
            a_el.push_attribute(("DisplayStyle", display));
            a_el.push_attribute(("XYZ", xyz_s.as_str()));
            a_el.push_attribute(("Components", sym));
            a_el.push_attribute(("Charge", chg_s.as_str()));
            a_el.push_attribute(("FormalSpin", spn_s.as_str()));
            if fixed[i] {
                a_el.push_attribute(("RestrictedProperties", "XYZ"));
            }
            w.write_event(Event::Empty(a_el))
                .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
        }

        w.write_event(Event::End(BytesEnd::new("Molecule")))
            .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
    }

    w.write_event(Event::End(BytesEnd::new("AtomisticTreeRoot")))
        .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;
    w.write_event(Event::End(BytesEnd::new("XSD")))
        .map_err(|e| StrucioError::InvalidData(format!("XML write error: {e}")))?;

    out.push(b'\n');
    Ok(())
}

/// Update coordinates (and optional `E:/F:` header) in an existing Materials Studio `.xsd`
/// template while preserving its bonds, display styles, and restrictions.
///
/// Requires identical atom order, unit cell (within `1e-10`), and full-fix mask.
pub fn format_frame_with_template(
    frame: &Frame,
    template_bytes: &[u8],
    energy: Option<f64>,
    fmax: Option<f64>,
) -> Result<Vec<u8>> {
    frame.validate()?;
    let source = parse_bytes(template_bytes)?;
    if source.numbers != frame.numbers {
        return Err(StrucioError::InvalidData(
            "XSD template atom order/species does not match frame".to_string(),
        ));
    }
    let src_cell = source.cell.ok_or_else(|| {
        StrucioError::InvalidData("XSD template mode requires a periodic cell".to_string())
    })?;
    let dst_cell = frame.cell.ok_or_else(|| {
        StrucioError::InvalidData("XSD template mode requires a periodic cell".to_string())
    })?;
    if !frame.pbc.iter().all(|&b| b) {
        return Err(StrucioError::InvalidData(
            "XSD template mode requires full 3D periodicity".to_string(),
        ));
    }
    if src_cell
        .iter()
        .zip(dst_cell.iter())
        .any(|(a, b)| (a - b).abs() > 1e-10)
    {
        return Err(StrucioError::InvalidData(
            "XSD template cell does not match frame cell".to_string(),
        ));
    }
    let src_fixed = resolve_full_fixed_mask(&source)?;
    let dst_fixed = resolve_full_fixed_mask(frame)?;
    if src_fixed != dst_fixed {
        return Err(StrucioError::InvalidData(
            "XSD template fixed-atom mask does not match frame".to_string(),
        ));
    }
    let frac = cartesian_to_fractional(&frame.positions, &dst_cell).ok_or_else(|| {
        StrucioError::InvalidData("singular unit cell in XSD template export".to_string())
    })?;
    let text = decode_xsd_bytes(template_bytes);
    let mut reader = XmlReader::from_str(&text);
    let mut out = Vec::with_capacity(template_bytes.len() + 64);
    let mut writer = XmlWriter::new(&mut out);
    let mut stack: Vec<String> = Vec::new();
    let mut atom_idx = 0usize;
    let mut buf = Vec::new();

    let rewrite_atom = |e: &BytesStart<'_>, idx: usize| -> Result<BytesStart<'static>> {
        let mut ne = BytesStart::new("Atom3d");
        let mut wrote_xyz = false;
        let xyz_val = format!(
            "{:.12},{:.12},{:.12}",
            frac[idx * 3],
            frac[idx * 3 + 1],
            frac[idx * 3 + 2]
        );
        for attr in e.attributes() {
            let attr = attr.map_err(|err| {
                StrucioError::parse("xsd", "template", format!("malformed attribute: {err}"))
            })?;
            let key = attr.key.as_ref();
            if key == "XYZ" {
                ne.push_attribute(("XYZ", xyz_val.as_str()));
                wrote_xyz = true;
            } else {
                let val = attr.normalized_value(quick_xml::XmlVersion::Explicit1_0).map_err(|err| {
                    StrucioError::parse("xsd", "template", format!("invalid attribute: {err}"))
                })?;
                ne.push_attribute((key, val.as_ref()));
            }
        }
        if !wrote_xyz {
            ne.push_attribute(("XYZ", xyz_val.as_str()));
        }
        Ok(ne.into_owned())
    };

    let rewrite_symm = |e: &BytesStart<'_>| -> Result<BytesStart<'static>> {
        let mut ne = BytesStart::new("SymmetrySystem");
        let e_val = energy.or(frame.energy);
        let f_val = fmax.or_else(|| frame.fmax(true));
        for attr in e.attributes() {
            let attr = attr.map_err(|err| {
                StrucioError::parse("xsd", "template", format!("malformed attribute: {err}"))
            })?;
            let key = attr.key.as_ref();
            let val = attr.normalized_value(quick_xml::XmlVersion::Explicit1_0).map_err(|err| {
                StrucioError::parse("xsd", "template", format!("invalid attribute: {err}"))
            })?;
            if key == "Name"
                && (e_val.is_some() || f_val.is_some())
                && val.starts_with("E:")
            {
                let parts: Vec<&str> = val.splitn(3, ' ').collect();
                let suffix = if parts.len() == 3 && parts[1].starts_with("F:") {
                    format!(" {}", parts[2])
                } else {
                    String::new()
                };
                let new_name = format!(
                    "E:{:.3} F:{:.3}{}",
                    e_val.unwrap_or(0.0),
                    f_val.unwrap_or(0.0),
                    suffix
                );
                ne.push_attribute(("Name", new_name.as_str()));
            } else {
                ne.push_attribute((key, val.as_ref()));
            }
        }
        Ok(ne.into_owned())
    };

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let tag = e.name().as_ref().to_string();
                let parent = stack.last().map(String::as_str);
                let out_ev = if tag == "Atom3d" && parent == Some("IdentityMapping") {
                    let ne = rewrite_atom(&e, atom_idx)?;
                    atom_idx += 1;
                    Event::Start(ne)
                } else if tag == "SymmetrySystem" {
                    Event::Start(rewrite_symm(&e)?)
                } else {
                    Event::Start(e.into_owned())
                };
                writer
                    .write_event(out_ev)
                    .map_err(|err| StrucioError::InvalidData(format!("XML write error: {err}")))?;
                stack.push(tag);
            }
            Ok(Event::Empty(e)) => {
                let tag = e.name().as_ref().to_string();
                let parent = stack.last().map(String::as_str);
                let out_ev = if tag == "Atom3d" && parent == Some("IdentityMapping") {
                    let ne = rewrite_atom(&e, atom_idx)?;
                    atom_idx += 1;
                    Event::Empty(ne)
                } else if tag == "SymmetrySystem" {
                    Event::Empty(rewrite_symm(&e)?)
                } else {
                    Event::Empty(e.into_owned())
                };
                writer
                    .write_event(out_ev)
                    .map_err(|err| StrucioError::InvalidData(format!("XML write error: {err}")))?;
            }
            Ok(Event::End(e)) => {
                stack.pop();
                writer
                    .write_event(Event::End(e.into_owned()))
                    .map_err(|err| StrucioError::InvalidData(format!("XML write error: {err}")))?;
            }
            Ok(Event::Eof) => break,
            Ok(ev) => {
                writer
                    .write_event(ev.into_owned())
                    .map_err(|err| StrucioError::InvalidData(format!("XML write error: {err}")))?;
            }
            Err(err) => {
                return Err(StrucioError::parse(
                    "xsd",
                    "template",
                    format!("XML parse error: {err}"),
                ));
            }
        }
        buf.clear();
    }

    if atom_idx != frame.n_atoms() {
        return Err(StrucioError::InvalidData(
            "template real Atom3d nodes could not all be updated".to_string(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_periodic_with_fixatoms_charge_spin() {
        let mut frame = Frame::new(
            vec![8, 22, 8],
            vec![
                0.0, 0.0, 0.0, //
                1.5, 1.5, 2.0, //
                3.0, 0.0, 4.0,
            ],
        )
        .unwrap();
        frame.cell = Some([6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 10.0]);
        frame.pbc = [true, true, true];
        frame.energy = Some(-12.345);
        frame.charges = Some(vec![-1.0, 2.0, -1.0]);
        frame.magmoms = Some(vec![0.0, 1.5, 0.0]);
        frame.constraints = vec![Constraint::FixAtoms {
            indices: vec![0, 2],
        }];

        let mut buf = Vec::new();
        format_frame_into(&frame, &mut buf).unwrap();
        let parsed = parse_bytes(&buf).unwrap();

        assert_eq!(parsed.numbers, vec![8, 22, 8]);
        assert_eq!(parsed.pbc, [true, true, true]);
        assert_eq!(parsed.fixed_indices(), vec![0, 2]);
        assert_eq!(parsed.charges.as_deref(), Some(&[-1.0, 2.0, -1.0][..]));
        assert_eq!(parsed.magmoms.as_deref(), Some(&[0.0, 1.5, 0.0][..]));
        for (a, b) in parsed.positions.iter().zip(frame.positions.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in parsed.cell.unwrap().iter().zip(frame.cell.unwrap().iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn parses_compressed_restriction_ranges_and_ignores_image_mapping() {
        let xml = r#"<?xml version="1.0" encoding="latin-1"?>
<XSD Version="6.0">
  <AtomisticTreeRoot ID="1">
    <SymmetrySystem ID="2" Name="test_sys">
      <MappingSet ID="10">
        <MappingFamily ID="11">
          <IdentityMapping ID="12">
            <Atom3d ID="4" Components="O1" XYZ="0,0,0"/>
            <Atom3d ID="5" Components="O2" XYZ="0.5,0,0"/>
            <Atom3d ID="6" Components="Ti" XYZ="0.5,0.5,0.5"/>
            <Atom3d ID="7" Components="C" XYZ="0.2,0.2,0.2"/>
            <SpaceGroup ID="20" AVector="5,0,0" BVector="0,5,0" CVector="0,0,5"/>
            <CompleteRestriction ID="21" RestrictsObjects="ci(3):2+4,6" RestrictsProperties="FractionalXYZ,FractionalXY,FractionalXYZ"/>
          </IdentityMapping>
          <ImageMapping ID="13">
            <Atom3d ID="99" Components="H" XYZ="0.9,0.9,0.9"/>
          </ImageMapping>
        </MappingFamily>
      </MappingSet>
    </SymmetrySystem>
  </AtomisticTreeRoot>
</XSD>"#;
        let frame = parse_bytes(xml.as_bytes()).unwrap();
        assert_eq!(frame.n_atoms(), 4);
        assert_eq!(frame.numbers, vec![8, 8, 22, 6]);
        // Atom 5 has FractionalXY (partial) -> must NOT be marked fixed!
        assert_eq!(frame.fixed_indices(), vec![0, 2]);
        assert_eq!(
            frame.info.get("xsd_name"),
            Some(&MetaValue::String("test_sys".to_string()))
        );
    }

    #[test]
    fn roundtrip_molecule_and_template_update() {
        let mut mol = Frame::new(vec![8, 1, 1], vec![0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0]).unwrap();
        mol.pbc = [false, false, false];
        let mut mbuf = Vec::new();
        format_frame_into(&mol, &mut mbuf).unwrap();
        let mp = parse_bytes(&mbuf).unwrap();
        assert_eq!(mp.pbc, [false, false, false]);
        assert!(mp.cell.is_none());
        assert_eq!(mp.numbers, vec![8, 1, 1]);

        let mut p = Frame::new(vec![29, 29], vec![0.0, 0.0, 0.0, 1.8, 1.8, 1.8]).unwrap();
        p.cell = Some([3.6, 0.0, 0.0, 0.0, 3.6, 0.0, 0.0, 0.0, 3.6]);
        p.pbc = [true, true, true];
        p.energy = Some(-5.0);
        p.constraints = vec![Constraint::FixAtoms { indices: vec![0] }];
        let mut tpl = Vec::new();
        format_frame_into(&p, &mut tpl).unwrap();

        let mut p2 = p.clone();
        p2.positions[3] = 1.9;
        let updated = format_frame_with_template(&p2, &tpl, Some(-6.5), Some(0.02)).unwrap();
        let parsed = parse_bytes(&updated).unwrap();
        assert!((parsed.positions[3] - 1.9).abs() < 1e-10);
        assert_eq!(parsed.fixed_indices(), vec![0]);
        assert_eq!(
            parsed.info.get("xsd_name"),
            Some(&MetaValue::String("E:-6.500 F:0.020 M:0.00".to_string()))
        );
    }

    #[test]
    fn rejects_partial_constraint_on_write() {
        let mut f = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        f.cell = Some([5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0]);
        f.pbc = [true, true, true];
        f.constraints = vec![Constraint::FixScaled {
            index: 0,
            mask: [true, true, false],
        }];
        let mut out = Vec::new();
        assert!(format_frame_into(&f, &mut out).is_err());
    }
}
