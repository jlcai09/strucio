use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{Result, StrucioError};
use crate::model::FormatKind;

/// I/O access mode. `SafePread` avoids `SIGBUS` on HPC network filesystems and active writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum IoMode {
    #[default]
    SafePread,
    Stream,
}

impl IoMode {
    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "safe" | "pread" | "safe-pread" | "safepread" => Some(Self::SafePread),
            "stream" | "buffered" => Some(Self::Stream),
            _ => None,
        }
    }
}

/// Lightweight cooperative cancellation token shared across parser/export workers.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    #[inline]
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(StrucioError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Non-fatal parser warning emitted during lenient/incomplete scans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseWarning {
    pub code: &'static str,
    pub message: String,
}

/// Summary of indexing/scanning status for a trajectory or structure file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScanReport {
    pub file_incomplete: bool,
    pub scan_completed: bool,
    pub warnings: Vec<ParseWarning>,
}

/// Frame selection specification for reading or exporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameSelection {
    All,
    Single(i64),
    Range {
        start: Option<i64>,
        stop: Option<i64>,
        step: i64,
    },
    Indices(Vec<i64>),
}

impl FrameSelection {
    /// Resolve selection against `n_frames` into concrete 0-based frame indices.
    pub fn resolve(&self, n_frames: usize) -> Result<Vec<usize>> {
        let len_i = n_frames as i64;
        let normalize = |idx: i64| -> Result<usize> {
            let resolved = if idx < 0 { len_i + idx } else { idx };
            if resolved < 0 || resolved >= len_i {
                Err(StrucioError::IndexOutOfBounds {
                    index: idx,
                    len: n_frames,
                })
            } else {
                Ok(resolved as usize)
            }
        };

        match self {
            Self::All => Ok((0..n_frames).collect()),
            Self::Single(idx) => {
                if n_frames == 0 {
                    return Err(StrucioError::IndexOutOfBounds {
                        index: *idx,
                        len: 0,
                    });
                }
                Ok(vec![normalize(*idx)?])
            }
            Self::Indices(list) => {
                let mut out = Vec::with_capacity(list.len());
                for &idx in list {
                    out.push(normalize(idx)?);
                }
                Ok(out)
            }
            Self::Range { start, stop, step } => {
                if *step == 0 {
                    return Err(StrucioError::InvalidData(
                        "slice step cannot be zero".to_string(),
                    ));
                }
                let mut out = Vec::new();
                if *step > 0 {
                    let s = start
                        .map(|v| {
                            let r = if v < 0 { len_i + v } else { v };
                            r.clamp(0, len_i)
                        })
                        .unwrap_or(0);
                    let e = stop
                        .map(|v| {
                            let r = if v < 0 { len_i + v } else { v };
                            r.clamp(0, len_i)
                        })
                        .unwrap_or(len_i);
                    let mut i = s;
                    while i < e {
                        out.push(i as usize);
                        match i.checked_add(*step) {
                            Some(next) => i = next,
                            None => break,
                        }
                    }
                } else {
                    let s = start
                        .map(|v| {
                            let r = if v < 0 { len_i + v } else { v };
                            r.clamp(-1, len_i - 1)
                        })
                        .unwrap_or(len_i - 1);
                    let e = stop
                        .map(|v| {
                            let r = if v < 0 { len_i + v } else { v };
                            r.clamp(-1, len_i - 1)
                        })
                        .unwrap_or(-1);
                    let mut i = s;
                    while i > e {
                        out.push(i as usize);
                        match i.checked_add(*step) {
                            Some(next) => i = next,
                            None => break,
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// Parse ASE-style slice string such as `":"`, `"-1"`, `"0:10:2"`, `"5"`.
    pub fn parse_str(spec: &str) -> Result<Self> {
        let s = spec.trim();
        if s.is_empty() || s == ":" {
            return Ok(Self::All);
        }
        if !s.contains(':') {
            let idx = s.parse::<i64>().map_err(|_| {
                StrucioError::InvalidData(format!("invalid frame index specification '{s}'"))
            })?;
            return Ok(Self::Single(idx));
        }
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() > 3 {
            return Err(StrucioError::InvalidData(format!(
                "invalid slice specification '{s}'"
            )));
        }
        let parse_opt = |p: &str| -> Result<Option<i64>> {
            let t = p.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<i64>().map(Some).map_err(|_| {
                    StrucioError::InvalidData(format!("invalid slice component '{t}' in '{s}'"))
                })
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
            return Err(StrucioError::InvalidData(
                "slice step cannot be zero".to_string(),
            ));
        }
        Ok(Self::Range { start, stop, step })
    }
}

/// Options controlling file opening and parsing.
#[derive(Debug, Clone, Default)]
pub struct ReadOptions {
    pub format: Option<FormatKind>,
    pub io_mode: IoMode,
    pub cancel: Option<CancelToken>,
}

/// Platform-safe positional read helper (`pread` on Unix).
#[cfg(unix)]
pub fn read_at_exact(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during positional read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(windows)]
pub fn read_at_exact(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during positional read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(all(not(unix), not(windows)))]
pub fn read_at_exact(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::Mutex;
    static SEEK_LOCK: Mutex<()> = Mutex::new(());
    let _guard = SEEK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut handle = file;
    handle.seek(SeekFrom::Start(offset))?;
    handle.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_step_slice_does_not_overflow() {
        let sel = FrameSelection::Range {
            start: Some(0),
            stop: Some(5),
            step: i64::MAX,
        };
        assert_eq!(sel.resolve(5).unwrap(), vec![0]);
    }
}
