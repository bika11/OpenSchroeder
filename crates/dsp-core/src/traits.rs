//! Core extensibility traits defined by Spec 0006 (`docs/specs/0006-open-ecosystem-orab-and-benchmarks.md`).

use crate::types::{
    CanonicalCorrection, DspError, ExportArtifact, ExportFormat, MeasurementResult, RoomGeometry,
    SpeakerPose, Vec3,
};

/// 1. Acoustic measurement & deconvolution engine.
pub trait MeasurementEngine: Send + Sync {
    fn analyze_capture(
        &self,
        channel: &str,
        recorded: &[f64],
        sample_rate: u32,
    ) -> Result<MeasurementResult, DspError>;
}

/// 2. Forward acoustic room simulator / surrogate model.
pub trait RoomModel: Send + Sync {
    fn predict_mag_db(
        &self,
        room: &RoomGeometry,
        speaker: &SpeakerPose,
        mic: Vec3,
        freqs_hz: &[f64],
    ) -> Result<Vec<f64>, DspError>;
}

/// 3. Iterative physical loudspeaker placement optimizer.
pub trait PlacementOptimizer: Send + Sync {
    fn propose_next_move(
        &self,
        history: &[(Vec<f64>, f64)],
        bounds: &[(f64, f64)],
    ) -> Result<Vec<f64>, DspError>;
}

/// 4. Digital room correction (DRC) solver producing a canonical correction model.
pub trait DrcSolver: Send + Sync {
    fn solve(
        &self,
        freqs_hz: &[f64],
        mag_db: &[f64],
        target_db: &[f64],
        sample_rate: u32,
        max_bands: usize,
    ) -> Result<CanonicalCorrection, DspError>;
}

/// 5. Output target serializer / exporter.
pub trait ExportTarget: Send + Sync {
    fn format(&self) -> ExportFormat;
    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError>;
}
