//! Pure-Rust loudspeaker placement coaching, dual-band shoebox room simulator,
//! sparse spike deconvolution, modal EnKF calibration, Bayesian optimization,
//! reciprocity multi-sub selection, and physical treatment calculators/CAD exporters.
//!
//! Clean-room implementation (`MIT OR Apache-2.0`) of OpenSchroeder Spec 0002.

pub mod bayes_opt;
pub mod diagnostics;
pub mod enkf;
pub mod room_sim;
pub mod sparse_spike;
pub mod sub_crawl;
pub mod treatments;

pub use bayes_opt::{placement_cost, PlacementPreset, PresetWeights, ResidualGpBo};
pub use diagnostics::{
    acoustic_strehl_per_freq, acoustic_strehl_ratio, analyze_grade, hilbert_envelope,
    FlaggedReflection, GradeReport, ReflectionSeverity,
};
pub use enkf::{enkf_predict_mag_db, modal_enkf_update, modal_enkf_update_with_rng};
pub use room_sim::{
    ism_early_reflections, ism_transfer_response, DualBandRoomModel, Eigenmode, IsmResult,
    ModeKind, Reflection, SbirNotch, WALL_NAMES,
};
pub use sparse_spike::sparse_spike_fista;
pub use sub_crawl::{
    reciprocity_sub_crawl_select, reciprocity_sub_crawl_select_single, SubCrawlResult,
};
pub use treatments::{
    coiled_metamaterial_openscad, coiled_metamaterial_plan, helmholtz_port_freq,
    helmholtz_slat_freq, membrane_trap_freq, miki_porous_absorber, miki_surface_impedance,
    qrd_diffuser, qrd_to_ascii_stl, qrd_to_openscad, CoiledMetamaterialSpec, MikiResult,
    QrdDiffuserSpec,
};

#[cfg(test)]
mod tests;
