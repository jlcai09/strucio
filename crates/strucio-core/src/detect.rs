use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::model::FormatKind;

const FLASHTRAJ_MAGIC: &[u8; 8] = b"FTRAJ001";
const ULM_MAGIC_A: &[u8; 8] = b"- of Ulm";
const ULM_MAGIC_B: &[u8; 8] = b"AFFormat";
const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Detect format using directory magic, file magic bytes, filename tokens, and extensions.
/// Rules mirror `chemssh/backend/app/services/file_types.py`.
pub fn detect_format(path: &Path) -> Option<FormatKind> {
    if path.is_dir() {
        let header = path.join("header.bin");
        let idx = path.join("chunks.idx");
        if header.is_file()
            && idx.is_file()
            && let Ok(mut f) = File::open(&header)
        {
            let mut magic = [0u8; 8];
            if f.read_exact(&mut magic).is_ok() && &magic == FLASHTRAJ_MAGIC {
                return Some(FormatKind::FlashTraj);
            }
        }
        return None;
    }

    // Content magic sniffing when file exists.
    if let Ok(mut f) = File::open(path) {
        let mut head = [0u8; 32];
        if let Ok(n) = f.read(&mut head) {
            if n >= 8 && (&head[..8] == ULM_MAGIC_A || &head[..8] == ULM_MAGIC_B) {
                return Some(FormatKind::AseTraj);
            }
            if n >= 16 && &head[..16] == SQLITE_MAGIC {
                return Some(FormatKind::AseDb);
            }
        }
    }

    let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let upper = file_name.to_ascii_uppercase();
    let lower = file_name.to_ascii_lowercase();

    if lower == "vasprun.xml" || lower == "vasp.xml" {
        return Some(FormatKind::VasprunXml);
    }

    // Handle double extensions like `.extxyz.gz` / `.extxyz.zst`.
    // Check explicit structure extensions BEFORE filename-token matching so names like
    // `POSCAR_converted.extxyz` classify as `ExtXyz`.
    let stripped = lower
        .strip_suffix(".gz")
        .or_else(|| lower.strip_suffix(".zst"))
        .unwrap_or(&lower);

    if stripped.ends_with(".extxyz") {
        return Some(FormatKind::ExtXyz);
    }
    if stripped.ends_with(".xyz") {
        return Some(FormatKind::Xyz);
    }
    if stripped.ends_with(".vasp") || stripped.ends_with(".poscar") {
        return Some(FormatKind::Poscar);
    }
    if stripped.ends_with(".traj") {
        return Some(FormatKind::AseTraj);
    }
    if stripped.ends_with(".db") {
        return Some(FormatKind::AseDb);
    }
    if stripped.ends_with(".xsd") || stripped.ends_with(".xtd") {
        return Some(FormatKind::Xsd);
    }
    if stripped.ends_with(".cif") {
        return Some(FormatKind::Cif);
    }
    if stripped.ends_with(".dump") || stripped.ends_with(".lammpstrj") || lower.starts_with("dump.") {
        return Some(FormatKind::LammpsDump);
    }
    if stripped.ends_with(".lammps")
        || stripped.ends_with(".lammpsdata")
        || stripped.ends_with(".lmp")
    {
        return Some(FormatKind::LammpsData);
    }
    if stripped.ends_with(".cube") || stripped.ends_with(".cub") {
        return Some(FormatKind::Cube);
    }
    if stripped.ends_with(".arc") {
        return Some(FormatKind::DmolArc);
    }
    if stripped.ends_with(".pdb") {
        return Some(FormatKind::Pdb);
    }
    if stripped.ends_with(".xsf") {
        return Some(FormatKind::Xsf);
    }

    let matches_token = |name: &str, token: &str| -> bool {
        name == token
            || name
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|part| part == token)
    };

    if matches_token(&upper, "POSCAR") || matches_token(&upper, "CONTCAR") {
        return Some(FormatKind::Poscar);
    }
    if matches_token(&upper, "XDATCAR") {
        return Some(FormatKind::Xdatcar);
    }
    if matches_token(&upper, "OUTCAR") {
        return Some(FormatKind::Outcar);
    }
    if upper == "CHG"
        || upper.starts_with("CHG.")
        || matches_token(&upper, "CHGCAR")
        || matches_token(&upper, "PARCHG")
        || matches_token(&upper, "AECCAR")
        || matches_token(&upper, "AECCAR0")
        || matches_token(&upper, "AECCAR1")
        || matches_token(&upper, "AECCAR2")
        || matches_token(&upper, "ELFCAR")
        || matches_token(&upper, "LOCPOT")
        || matches_token(&upper, "DIFFCHG")
        || matches_token(&upper, "CHGDIFF")
    {
        return Some(FormatKind::Chgcar);
    }

    None
}

/// Check whether raw header bytes look like a legacy Python pickle `.traj` file.
pub fn is_legacy_pickle_traj_header(slice: &[u8]) -> bool {
    if slice.len() < 2 {
        return false;
    }
    // ASE legacy `PickleTrajectory` writes the literal ASCII header `PickleTrajectory`.
    if slice.windows(16).any(|w| w == b"PickleTrajectory") {
        return true;
    }
    // Pickle protocol 2..5 starts with 0x80 <proto>, or ASCII protocol 0/1 starts with `(`, `ccop`.
    if slice[0] == 0x80 && (2..=5).contains(&slice[1]) {
        return true;
    }
    slice[0] == b'(' || (slice.len() >= 4 && &slice[..4] == b"ccop")
}

/// Detect whether a path is a legacy Python pickle `.traj` file.
pub fn is_legacy_pickle_traj(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut head = [0u8; 128];
    let Ok(n) = f.read(&mut head) else {
        return false;
    };
    is_legacy_pickle_traj_header(&head[..n])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_precedence_and_legacy_pickle_signature() {
        assert_eq!(
            detect_format(Path::new("POSCAR_converted.extxyz")),
            Some(FormatKind::ExtXyz)
        );
        assert_eq!(detect_format(Path::new("POSCAR")), Some(FormatKind::Poscar));
        assert_eq!(
            detect_format(Path::new("CONTCAR_relax")),
            Some(FormatKind::Poscar)
        );

        let dir = tempfile::tempdir().unwrap();
        let legacy = dir.path().join("old.traj");
        std::fs::write(&legacy, b"PickleTrajectory...").unwrap();
        assert!(is_legacy_pickle_traj(&legacy));
    }
}
