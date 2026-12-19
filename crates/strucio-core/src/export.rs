//! Synchronous export primitives, frame selection, and atomic temp-file publication.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{Result, StrucioError};
use crate::formats::{ase_traj, extxyz, poscar, xsd};
use crate::io::{CancelToken, FrameSelection};
use crate::model::{FormatKind, Frame};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Compression mode shared by sync and async export pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Compression {
    #[default]
    None,
    Gzip,
    Zstd(i32),
}

/// Shared export options consumed by both sync `export_frames_sync` and `strucio-async::ExportJob`.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub format: FormatKind,
    pub selection: FrameSelection,
    pub atomic: bool,
    pub compression: Compression,
    pub max_inflight_bytes: usize,
    pub workers: usize,
    pub energy_max: Option<f64>,
    pub fmax_max: Option<f64>,
    pub poscar_direct: bool,
}

impl ExportOptions {
    pub fn new(format: FormatKind) -> Self {
        Self {
            format,
            selection: FrameSelection::All,
            atomic: true,
            compression: Compression::None,
            max_inflight_bytes: 64 * 1024 * 1024,
            workers: 0,
            energy_max: None,
            fmax_max: None,
            poscar_direct: true,
        }
    }
}

/// Atomic temporary output file: writes to a sibling `.tmp` file, calls `sync_all`,
/// then renames to the target path on `commit()`. Automatically deletes the temp file on drop.
pub struct TempAtomicFile {
    target: PathBuf,
    temp: PathBuf,
    file: Option<File>,
    committed: bool,
}

impl TempAtomicFile {
    pub fn create<P: AsRef<Path>>(target: P) -> Result<Self> {
        let target = target.as_ref().to_path_buf();
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let name = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let pid = std::process::id();

        let mut last_err = None;
        for _ in 0..64 {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let temp = parent.join(format!(".{name}.strucio-{pid}-{seq}.tmp"));
            match OpenOptions::new()
                .create_new(true)
                .read(true)
                .write(true)
                .open(&temp)
            {
                Ok(file) => {
                    return Ok(Self {
                        target,
                        temp,
                        file: Some(file),
                        committed: false,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some((temp, e));
                    continue;
                }
                Err(e) => return Err(StrucioError::io(&temp, e)),
            }
        }
        let (path, err) = last_err.unwrap();
        Err(StrucioError::io(&path, err))
    }

    pub fn temp_path(&self) -> &Path {
        &self.temp
    }

    pub fn target_path(&self) -> &Path {
        &self.target
    }

    pub fn file_mut(&mut self) -> &mut File {
        self.file.as_mut().expect("TempAtomicFile already committed")
    }

    /// Temporarily take ownership of the underlying `File` handle while keeping
    /// the temp-file cleanup guard armed.
    pub fn take_file(&mut self) -> File {
        self.file.take().expect("TempAtomicFile file already taken")
    }

    /// Return the underlying `File` handle prior to calling `commit()`.
    pub fn restore_file(&mut self, file: File) {
        self.file = Some(file);
    }

    /// Flush, fsync, and atomically rename the temporary file over the target path.
    pub fn commit(mut self) -> Result<()> {
        if let Some(mut f) = self.file.take() {
            f.flush().map_err(|e| StrucioError::io(&self.temp, e))?;
            f.sync_all().map_err(|e| StrucioError::io(&self.temp, e))?;
            drop(f);
        }
        std::fs::rename(&self.temp, &self.target).map_err(|e| StrucioError::io(&self.target, e))?;
        self.committed = true;
        Ok(())
    }

    /// Explicitly remove the temporary file without publishing.
    pub fn abort(mut self) {
        self.file.take();
        let _ = std::fs::remove_file(&self.temp);
        self.committed = true;
    }
}

impl Drop for TempAtomicFile {
    fn drop(&mut self) {
        if !self.committed {
            self.file.take();
            let _ = std::fs::remove_file(&self.temp);
        }
    }
}

/// Write a sequence of frames synchronously to `output_path` in the requested format.
pub fn export_frames_sync<P: AsRef<Path>>(
    frames: &[Frame],
    output_path: P,
    options: &ExportOptions,
    cancel: Option<&CancelToken>,
) -> Result<usize> {
    if options.compression != Compression::None {
        return Err(StrucioError::InvalidData(
            "compressed export requires strucio-async pipeline".to_string(),
        ));
    }
    let indices = options.selection.resolve(frames.len())?;
    let mut selected = Vec::with_capacity(indices.len());
    for i in indices {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        let f = &frames[i];
        if let Some(e_max) = options.energy_max
            && let Some(e) = f.energy
            && e > e_max
        {
            continue;
        }
        if let Some(f_max) = options.fmax_max
            && let Some(fm) = f.fmax(true)
            && fm > f_max
        {
            continue;
        }
        selected.push(f);
    }

    let out_path = output_path.as_ref();
    match options.format {
        FormatKind::ExtXyz | FormatKind::Xyz => {
            if options.atomic {
                let mut tmp = TempAtomicFile::create(out_path)?;
                {
                    let mut bw = BufWriter::with_capacity(256 * 1024, tmp.file_mut());
                    let mut buf = Vec::new();
                    for f in &selected {
                        if let Some(tok) = cancel {
                            tok.check()?;
                        }
                        buf.clear();
                        extxyz::format_frame_into(f, &mut buf)?;
                        bw.write_all(&buf).map_err(|e| StrucioError::io(out_path, e))?;
                    }
                    bw.flush().map_err(|e| StrucioError::io(out_path, e))?;
                }
                tmp.commit()?;
            } else {
                let f = File::create(out_path).map_err(|e| StrucioError::io(out_path, e))?;
                let mut bw = BufWriter::with_capacity(256 * 1024, f);
                let mut buf = Vec::new();
                for frame in &selected {
                    if let Some(tok) = cancel {
                        tok.check()?;
                    }
                    buf.clear();
                    extxyz::format_frame_into(frame, &mut buf)?;
                    bw.write_all(&buf).map_err(|e| StrucioError::io(out_path, e))?;
                }
                bw.flush().map_err(|e| StrucioError::io(out_path, e))?;
            }
            Ok(selected.len())
        }
        FormatKind::Poscar => {
            if selected.len() != 1 {
                return Err(StrucioError::InvalidData(format!(
                    "POSCAR export requires exactly 1 selected frame, got {}",
                    selected.len()
                )));
            }
            let mut buf = Vec::new();
            poscar::format_frame_into(selected[0], options.poscar_direct, &mut buf)?;
            if options.atomic {
                let mut tmp = TempAtomicFile::create(out_path)?;
                tmp.file_mut()
                    .write_all(&buf)
                    .map_err(|e| StrucioError::io(out_path, e))?;
                tmp.commit()?;
            } else {
                std::fs::write(out_path, &buf).map_err(|e| StrucioError::io(out_path, e))?;
            }
            Ok(1)
        }
        FormatKind::AseTraj => {
            if options.atomic {
                let mut tmp = TempAtomicFile::create(out_path)?;
                let temp_path = tmp.temp_path().to_path_buf();
                let file = tmp.take_file();
                let mut w = ase_traj::AseTrajWriter::from_file(file, temp_path)?;
                for f in &selected {
                    if let Some(tok) = cancel {
                        tok.check()?;
                    }
                    w.write_frame(f)?;
                }
                let file = w.finish_into_file()?;
                tmp.restore_file(file);
                tmp.commit()?;
            } else {
                let mut w = ase_traj::AseTrajWriter::create(out_path)?;
                for f in &selected {
                    if let Some(tok) = cancel {
                        tok.check()?;
                    }
                    w.write_frame(f)?;
                }
                w.finish()?;
            }
            Ok(selected.len())
        }
        FormatKind::Xsd => {
            if selected.len() != 1 {
                return Err(StrucioError::InvalidData(format!(
                    "XSD export requires exactly 1 selected frame, got {}",
                    selected.len()
                )));
            }
            let mut buf = Vec::new();
            xsd::format_frame_into(selected[0], &mut buf)?;
            if options.atomic {
                let mut tmp = TempAtomicFile::create(out_path)?;
                tmp.file_mut()
                    .write_all(&buf)
                    .map_err(|e| StrucioError::io(out_path, e))?;
                tmp.commit()?;
            } else {
                std::fs::write(out_path, &buf).map_err(|e| StrucioError::io(out_path, e))?;
            }
            Ok(1)
        }
        other => Err(StrucioError::unsupported(
            other.as_str(),
            "export for this format is not yet implemented",
            Some("ase"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_atomic_file_commits_and_cleans_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("out.txt");
        let mut tmp = TempAtomicFile::create(&target).unwrap();
        let tmp_path = tmp.temp_path().to_path_buf();
        tmp.file_mut().write_all(b"hello").unwrap();
        assert!(!target.exists());
        tmp.commit().unwrap();
        assert!(target.exists());
        assert!(!tmp_path.exists());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "hello");

        let dropped_target = dir.path().join("aborted.txt");
        let dropped_tmp_path;
        {
            let mut t2 = TempAtomicFile::create(&dropped_target).unwrap();
            dropped_tmp_path = t2.temp_path().to_path_buf();
            t2.file_mut().write_all(b"partial").unwrap();
        }
        assert!(!dropped_target.exists());
        assert!(!dropped_tmp_path.exists());
    }

    #[test]
    fn sync_export_extxyz_poscar_and_traj() {
        let dir = tempfile::tempdir().unwrap();
        let mut f0 = Frame::new(vec![1], vec![0.0, 0.0, 0.0]).unwrap();
        f0.cell = Some([5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0]);
        f0.pbc = [true, true, true];
        f0.energy = Some(-2.0);
        let mut f1 = f0.clone();
        f1.energy = Some(5.0);

        let mut opts = ExportOptions::new(FormatKind::ExtXyz);
        opts.energy_max = Some(0.0);
        let xyz_out = dir.path().join("filtered.extxyz");
        assert_eq!(
            export_frames_sync(&[f0.clone(), f1.clone()], &xyz_out, &opts, None).unwrap(),
            1
        );
        let traj_out = dir.path().join("all.traj");
        assert_eq!(
            export_frames_sync(
                &[f0.clone(), f1.clone()],
                &traj_out,
                &ExportOptions::new(FormatKind::AseTraj),
                None
            )
            .unwrap(),
            2
        );
        let pos_out = dir.path().join("POSCAR");
        let mut p_opts = ExportOptions::new(FormatKind::Poscar);
        p_opts.selection = FrameSelection::Indices(vec![-1]);
        assert_eq!(
            export_frames_sync(&[f0, f1], &pos_out, &p_opts, None).unwrap(),
            1
        );
    }
}
