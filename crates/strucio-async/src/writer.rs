//! Atomic streaming output sink supporting raw, gzip (`zlib-rs`), and zstd compression.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use flate2::write::GzEncoder;
use strucio_core::{Compression, Result, StrucioError, TempAtomicFile};

use crate::budget::SharedState;

const IO_BUF_BYTES: usize = 256 * 1024;

struct CountingWriter<W: Write> {
    inner: W,
    state: Arc<SharedState>,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.state.add_bytes_written(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

enum EncoderKind {
    None(BufWriter<CountingWriter<File>>),
    Gzip(GzEncoder<BufWriter<CountingWriter<File>>>),
    Zstd(zstd::stream::write::Encoder<'static, BufWriter<CountingWriter<File>>>),
}

/// Destination sink that optionally writes through `TempAtomicFile` and a streaming compressor.
///
/// If dropped without calling `commit()`, the underlying temporary file is automatically removed.
pub struct OutputSink {
    target: PathBuf,
    temp: Option<TempAtomicFile>,
    encoder: Option<EncoderKind>,
}

impl OutputSink {
    pub fn open(
        output_path: &Path,
        atomic: bool,
        compression: Compression,
        state: Arc<SharedState>,
    ) -> Result<Self> {
        let (file, temp, err_path) = if atomic {
            let mut tmp = TempAtomicFile::create(output_path)?;
            let err_path = tmp.temp_path().to_path_buf();
            let file = tmp.take_file();
            (file, Some(tmp), err_path)
        } else {
            let file = File::create(output_path).map_err(|e| StrucioError::io(output_path, e))?;
            (file, None, output_path.to_path_buf())
        };

        let counting = CountingWriter { inner: file, state };
        let bw = BufWriter::with_capacity(IO_BUF_BYTES, counting);
        let encoder = match compression {
            Compression::None => EncoderKind::None(bw),
            Compression::Gzip => EncoderKind::Gzip(GzEncoder::new(bw, flate2::Compression::default())),
            Compression::Zstd(level) => {
                let enc = zstd::stream::write::Encoder::new(bw, level)
                    .map_err(|e| StrucioError::io(&err_path, e))?;
                EncoderKind::Zstd(enc)
            }
        };

        Ok(Self {
            target: output_path.to_path_buf(),
            temp,
            encoder: Some(encoder),
        })
    }

    pub fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        let path = self.temp.as_ref().map(|t| t.temp_path()).unwrap_or(&self.target);
        let enc = self.encoder.as_mut().expect("OutputSink already committed");
        let res = match enc {
            EncoderKind::None(w) => w.write_all(bytes),
            EncoderKind::Gzip(w) => w.write_all(bytes),
            EncoderKind::Zstd(w) => w.write_all(bytes),
        };
        res.map_err(|e| StrucioError::io(path, e))
    }

    /// Finish compression trailers, flush, fsync, and atomically rename (if `atomic=true`).
    pub fn commit(mut self) -> Result<()> {
        let path = self
            .temp
            .as_ref()
            .map(|t| t.temp_path().to_path_buf())
            .unwrap_or_else(|| self.target.clone());
        let enc = self.encoder.take().expect("OutputSink already committed");
        let mut bw = match enc {
            EncoderKind::None(w) => w,
            EncoderKind::Gzip(w) => w.finish().map_err(|e| StrucioError::io(&path, e))?,
            EncoderKind::Zstd(w) => w.finish().map_err(|e| StrucioError::io(&path, e))?,
        };
        bw.flush().map_err(|e| StrucioError::io(&path, e))?;
        let counting = bw
            .into_inner()
            .map_err(|e| StrucioError::io(&path, e.into_error()))?;
        let file = counting.inner;
        if let Some(mut tmp) = self.temp.take() {
            tmp.restore_file(file);
            tmp.commit()?;
        } else {
            file.sync_all().map_err(|e| StrucioError::io(&path, e))?;
        }
        Ok(())
    }
}
