//! Perceptual digital room correction (DRC) solver & psychoacoustic toolkit.
//!
//! Pure-Rust clean-room implementation of OpenSchroeder Spec 0003.

mod analysis;
mod biquad;
mod fir;

pub use analysis::{
    anchor_target_curve, cam_to_hz, cepstrum_min_phase_split, erb_cam, fazenda_decay_limit,
    fdw_response, iso226_2023_loudness_delta, nmp_null_mask, roex_excitation_pattern,
    room_knowledge_pct, spatial_rms_average, spatial_rms_average_2d, water_filling_boost_budget,
};
pub use biquad::{
    biquad_mag_db, biquad_phase_rad, fit_peq_biquads, optimize_apf_crossover, rbj_biquad_coeffs,
    ApfCrossoverSolution, ApfTarget,
};
pub use fir::{
    compute_pareto_frontier, solve_minimax_fir_clarabel, synthesize_mixed_phase_fir,
    transient_punch_delta_db, virtual_bass_chebyshev, MinimaxFirSolution, ParetoFrontier,
    ParetoPoint,
};

use crate::traits::DrcSolver;
use crate::types::{CanonicalChannelCorrection, CanonicalCorrection, DspError};

/// Default perceptual DRC solver implementing [`DrcSolver`].
#[derive(Debug, Clone)]
pub struct PerceptualDrcSolver {
    pub default_boost_limit_db: f64,
    pub schroeder_hz: f64,
    pub above_schroeder_boost_limit_db: f64,
    pub label: String,
}

impl Default for PerceptualDrcSolver {
    fn default() -> Self {
        Self {
            default_boost_limit_db: 3.0,
            schroeder_hz: 250.0,
            above_schroeder_boost_limit_db: 1.5,
            label: "OpenSchroeder Perceptual DRC".to_string(),
        }
    }
}

impl DrcSolver for PerceptualDrcSolver {
    fn solve(
        &self,
        freqs_hz: &[f64],
        mag_db: &[f64],
        target_db: &[f64],
        sample_rate: u32,
        max_bands: usize,
    ) -> Result<CanonicalCorrection, DspError> {
        let fs = sample_rate as f64;
        let (_offset, anchored, preamp_db) =
            anchor_target_curve(freqs_hz, mag_db, target_db, None, 4.0, 1.0)?;

        let boost_limits: Vec<f64> = freqs_hz
            .iter()
            .map(|&f| {
                if f <= self.schroeder_hz {
                    self.default_boost_limit_db
                } else {
                    self.above_schroeder_boost_limit_db
                }
            })
            .collect();

        let biquads = fit_peq_biquads(freqs_hz, mag_db, &anchored, &boost_limits, max_bands, fs)?;

        // Compute total applied EQ curve to report accurate headroom loss
        let mut total_eq = vec![0.0; freqs_hz.len()];
        for band in &biquads {
            let coeffs = rbj_biquad_coeffs(band.kind, band.freq_hz, band.gain_db, band.q, fs)?;
            let m = biquad_mag_db(&coeffs, freqs_hz, fs);
            for (t, v) in total_eq.iter_mut().zip(m.iter()) {
                *t += *v;
            }
        }
        let max_boost = total_eq.iter().copied().fold(0.0_f64, f64::max);
        let safe_preamp = preamp_db.min(-max_boost - 0.5);

        Ok(CanonicalCorrection {
            sample_rate,
            preamp_db: safe_preamp,
            channels: vec![CanonicalChannelCorrection {
                channel: "stereo".to_string(),
                biquads,
                fir_taps: None,
                fir_sample_rate: sample_rate,
                delay_ms: 0.0,
                invert_polarity: false,
            }],
            label: self.label.clone(),
            estimated_headroom_loss_db: max_boost,
            max_pre_ring_db: -120.0,
            transient_crest_delta_db: 0.0,
        })
    }
}

#[cfg(test)]
mod tests;
