//! OpenSchroeder pure-Rust DSP core (`MIT OR Apache-2.0`).
//!
//! Zero UI, filesystem, or audio hardware dependencies so the exact same engine
//! runs on Linux, Windows, Android, Python (`PyO3`), and WebAssembly (`AudioWorklet`).

pub mod convolver;
pub mod drc;
pub mod measurement;
pub mod placement;
pub mod preference;
pub mod room_mesh;
pub mod traits;
pub mod types;
pub mod ux;

pub use traits::*;
pub use types::*;
