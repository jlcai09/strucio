use std::path::PathBuf;
use thiserror::Error;

/// Unified error type returned by `strucio-core`.
#[derive(Debug, Error)]
pub enum StrucioError {
    #[error("I/O error on {path:?}: {source}")]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    #[error("parse error in {format} at offset/line {location}: {message}")]
    Parse {
        format: &'static str,
        location: String,
        message: String,
    },

    #[error("invalid data: {0}")]
    InvalidData(String),

    #[error("unsupported format '{format}': {reason}")]
    UnsupportedFormat {
        format: String,
        reason: String,
        fallback: Option<&'static str>,
    },

    #[error("could not detect structure format for {0}")]
    FormatDetection(PathBuf),

    #[error("frame index {index} out of bounds for length {len}")]
    IndexOutOfBounds { index: i64, len: usize },

    #[error("operation cancelled")]
    Cancelled,
}

impl StrucioError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }

    pub fn io_plain(source: std::io::Error) -> Self {
        Self::Io { path: None, source }
    }

    pub fn parse(format: &'static str, location: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Parse {
            format,
            location: location.into(),
            message: message.into(),
        }
    }

    pub fn unsupported(
        format: impl Into<String>,
        reason: impl Into<String>,
        fallback: Option<&'static str>,
    ) -> Self {
        Self::UnsupportedFormat {
            format: format.into(),
            reason: reason.into(),
            fallback,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }

    pub fn fallback(&self) -> Option<&'static str> {
        match self {
            Self::UnsupportedFormat { fallback, .. } => *fallback,
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, StrucioError>;
