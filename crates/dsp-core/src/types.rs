//! Canonical OpenSchroeder data types shared across all crates, bindings, and `.orab` bundles.

use serde::{Deserialize, Serialize};

/// Canonical 3D coordinate in meters (right-handed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn dist(&self, other: &Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Parametric biquad filter type (RBJ Audio EQ Cookbook + All-Pass).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BiquadKind {
    Peaking,
    LowShelf,
    HighShelf,
    AllPass1,
    AllPass2,
}

/// Canonical single parametric biquad band.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BiquadBand {
    pub kind: BiquadKind,
    pub freq_hz: f64,
    pub gain_db: f64,
    pub q: f64,
    pub enabled: bool,
}

/// Normalized second-order section coefficients (a0 normalized to 1.0).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SosCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

/// Canonical per-channel room correction artifact decoupled from execution targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalChannelCorrection {
    pub channel: String,
    pub biquads: Vec<BiquadBand>,
    pub fir_taps: Option<Vec<f64>>,
    pub fir_sample_rate: u32,
    pub delay_ms: f64,
    pub invert_polarity: bool,
}

/// Canonical complete room correction model exported to PipeWire, CamillaDSP, EqAPO, Wavelet, WiiM, etc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalCorrection {
    pub sample_rate: u32,
    pub preamp_db: f64,
    pub channels: Vec<CanonicalChannelCorrection>,
    pub label: String,
    pub estimated_headroom_loss_db: f64,
    pub max_pre_ring_db: f64,
    pub transient_crest_delta_db: f64,
}

/// Shoebox room geometry and per-wall octave/broadband absorption coefficients.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomGeometry {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    /// `[x0, x1, y0, y1, z0, z1]` absorption coefficients in `(0.0, 1.0)`.
    pub alphas: [f64; 6],
    pub speed_of_sound: f64,
}

impl Default for RoomGeometry {
    fn default() -> Self {
        Self {
            lx: 4.8,
            ly: 6.0,
            lz: 2.7,
            alphas: [0.18, 0.22, 0.16, 0.20, 0.30, 0.15],
            speed_of_sound: 343.0,
        }
    }
}

impl RoomGeometry {
    pub fn volume_m3(&self) -> f64 {
        self.lx * self.ly * self.lz
    }

    pub fn surface_area_m2(&self) -> f64 {
        2.0 * (self.lx * self.ly + self.lx * self.lz + self.ly * self.lz)
    }

    pub fn max_dim(&self) -> f64 {
        self.lx.max(self.ly).max(self.lz)
    }
}

/// Speaker pose and optional acoustic metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerPose {
    pub channel: String,
    pub position: Vec3,
    pub toe_in_deg: f64,
    pub model: Option<String>,
    pub f3_hz: Option<f64>,
}

/// Single impulse response capture with provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementResult {
    pub channel: String,
    pub sample_rate: u32,
    pub ir: Vec<f64>,
    pub peak_idx: usize,
    pub drift_ppm: f64,
    pub snr_db: f64,
    pub quality_ok: bool,
    pub warnings: Vec<String>,
}

/// Target export format identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportFormat {
    EqualizerApoTxt,
    PipeWireFilterChain,
    EasyEffectsPreset,
    CamillaDspYaml,
    WaveletGraphicEq,
    PowerampJson,
    MiniDspBiquads,
    WiimPeqJson,
}

/// Serialized output artifact for an external target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportArtifact {
    pub format: ExportFormat,
    pub filename: String,
    pub content: String,
}

/// Common error type for pure DSP operations.
#[derive(Debug, thiserror::Error)]
pub enum DspError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("solver failed: {0}")]
    SolverFailed(String),
    #[error("insufficient data: {0}")]
    InsufficientData(String),
}
