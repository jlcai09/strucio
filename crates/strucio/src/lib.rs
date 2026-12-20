//! Unified facade crate for `strucio`.
//!
//! Re-exports [`strucio_core`] at the crate root, and optionally exposes
//! [`async_io`] (`feature = "async"`) and [`wire`] (`feature = "wire"`).
//!
//! ```toml
//! [dependencies]
//! strucio = "0.1"
//! ```

pub use strucio_core::*;

#[cfg(feature = "async")]
pub use strucio_async as async_io;

#[cfg(feature = "wire")]
pub use strucio_wire as wire;
