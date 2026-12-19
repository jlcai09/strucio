//! Bounded 3-stage asynchronous export pipeline and streaming writer for `strucio`.
//!
//! No `tokio` runtime is required on the default build path: formatting, compression
//! (`zlib-rs` gzip or `zstd`), and atomic file publication run on dedicated OS threads
//! coordinated with a byte-bounded backpressure budget and lock-free buffer pool.

pub mod budget;
pub mod pipeline;
pub mod writer;

pub use budget::{ExportProgress, JobState};
pub use pipeline::{
    AsyncWriter, BackpressurePolicy, CancelHandle, ExportJob, ExportResult, PushError,
};
pub use strucio_core;
