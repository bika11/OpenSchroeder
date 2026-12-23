//! Zero-friction Magic Mode UX primitives: Sound Score card, Jargon Guard & Dictionary,
//! pure-analog physical knob/sub-plate recommendations, and audition stems (Spec 0004).

pub mod stems;
pub use stems::{
    encode_stereo_wav_pcm16, render_lufs_matched_pair, render_taste_stem, synthesize_stem,
    taste_params_to_biquads, AuditionStem, MAX_STEM_PEAK,
};

use crate::types::DspError;
use serde::{Deserialize, Serialize};

/// Plain-language banned jargon tokens forbidden in Magic Mode UI (Spec 0004 §2.5 & §5).
pub const BANNED_MAGIC_JARGON: &[&str] = &[
    "Schroeder",
    "SBIR",
    "minimum-phase",
    "minimum phase",
    "FDW",
    "cepstrum",
    "cepstral",
    "NMP",
    "ETC",
    "biquad",
    "Q-factor",
    "Kirkeby",
    "SOCP",
    "group delay",
    "excess phase",
    "all-pass",
    "APF",
    "FIR",
    "IIR",
];

const SHORT_ACRONYMS: &[&str] = &["SBIR", "FDW", "NMP", "ETC", "SOCP", "APF", "FIR", "IIR"];

fn contains_word_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    let n_bytes = n.len();
    let h_bytes = h.as_bytes();
    let mut start = 0;
    while let Some(pos) = h[start..].find(&n) {
        let abs_start = start + pos;
        let abs_end = abs_start + n_bytes;
        let left_ok = abs_start == 0 || !h_bytes[abs_start - 1].is_ascii_alphanumeric();
        let right_ok = abs_end >= h_bytes.len() || !h_bytes[abs_end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs_start + 1;
    }
    false
}

/// Find every banned Magic Mode jargon token present in `text`.
pub fn find_banned_jargon(text: &str) -> Vec<&'static str> {
    let lower = text.to_ascii_lowercase();
    BANNED_MAGIC_JARGON
        .iter()
        .copied()
        .filter(|&term| {
            if SHORT_ACRONYMS.contains(&term) {
                contains_word_ci(text, term)
            } else {
                lower.contains(&term.to_ascii_lowercase())
            }
        })
        .collect()
}

/// Returns `true` if `text` contains any banned Magic Mode jargon token.
pub fn contains_banned_jargon(text: &str) -> bool {
    !find_banned_jargon(text).is_empty()
}

/// Jargon Translation Dictionary (Spec 0004 §3.3): maps technical DSP terms to plain English.
pub fn translate_term(key: &str) -> Option<&'static str> {
    match key.trim().to_ascii_lowercase().as_str() {
        "schroeder" | "schroeder_frequency" => {
            Some("Bass Zone — where your room's shape changes how notes sound")
        }
        "sbir" => Some("Wall Echo Dip — bass canceling out after bouncing off the wall behind your speaker"),
        "minimum-phase" | "minimum phase" | "minimum_phase" => {
            Some("Fixable Bump — a sound change your player can smooth cleanly")
        }
        "nmp" | "non-minimum-phase" | "nmp_null" => {
            Some("Unfixable Room Dip — a quiet spot best fixed by nudging a speaker, not boosting volume")
        }
        "fdw" => Some("Focused Listening View — looks closer at what your ears hear first"),
        "cepstrum" | "cepstral" => Some("Direct-vs-Room Split — separates the speaker from wall echoes"),
        "etc" | "energy_time_curve" => Some("Echo Timeline — shows which wall or table bounces sound back first"),
        "biquad" | "peq" | "iir" => Some("Precision Tone Knob — gently trims a single boomy note"),
        "fir" | "kirkeby" => Some("Full Timing Filter — tunes both tone and speaker arrival together"),
        "group_delay" | "group delay" => Some("Note Timing — how tightly deep bass lands with the drums"),
        "excess_phase" | "excess phase" => Some("Room Timing Shift — extra delay added by wall reflections"),
        "q" | "q-factor" => Some("Knob Width — narrow fixes one note, wide warms a whole range"),
        "pre_ringing" | "pre-ringing" => Some("Pre-Echo — faint chirp heard just before a drum hit"),
        "lufs" => Some("Perceived Loudness — keeps Before and After at the exact same volume"),
        "apf" | "all-pass" => Some("Phase Blend — helps your subwoofer and main speakers push air together"),
        "socp" | "clarabel" => Some("Wide-Sofa Optimizer — balances the sound across every seat"),
        _ => None,
    }
}

/// Four plain-English Magic Mode bars (`0..=100`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SoundScoreBars {
    pub bass: f64,
    pub vocals: f64,
    pub balance: f64,
    pub clarity: f64,
}

/// Single highest-impact physical quick win shown on the Magic Mode card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuickWin {
    pub title: String,
    pub action: String,
    pub estimated_gain_points: f64,
}

/// Magic Mode summary card (`0–100` score + 4 plain bars + #1 physical quick win).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoundScoreCard {
    pub score: f64,
    pub bars: SoundScoreBars,
    pub quick_win: QuickWin,
}

fn band_mae_db(freqs: &[f64], err: &[f64], f_lo: f64, f_hi: f64) -> Option<f64> {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for (&f, &e) in freqs.iter().zip(err.iter()) {
        if f >= f_lo && f <= f_hi {
            sum += e.abs();
            cnt += 1;
        }
    }
    if cnt == 0 {
        None
    } else {
        Some(sum / cnt as f64)
    }
}

fn mae_to_bar(mae_db: f64) -> f64 {
    (100.0 - 9.0 * mae_db).clamp(0.0, 100.0)
}

/// Compute a jargon-free [`SoundScoreCard`] from measured vs. target magnitude response.
pub fn compute_sound_score(
    freqs_hz: &[f64],
    mag_db: &[f64],
    target_db: &[f64],
) -> Result<SoundScoreCard, DspError> {
    let n = freqs_hz.len();
    if n == 0 || mag_db.len() != n || target_db.len() != n {
        return Err(DspError::InvalidInput(
            "freqs_hz, mag_db, and target_db must be non-empty with equal length".into(),
        ));
    }

    // Center error by median offset so overall playback volume does not penalize score
    let mut raw_err: Vec<f64> = mag_db
        .iter()
        .zip(target_db.iter())
        .map(|(&m, &t)| m - t)
        .collect();
    let mut sorted = raw_err.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted[n / 2];
    for e in &mut raw_err {
        *e -= med;
    }

    let bass_mae = band_mae_db(freqs_hz, &raw_err, 30.0, 200.0);
    let vocal_mae = band_mae_db(freqs_hz, &raw_err, 250.0, 3500.0);
    let treble_mae = band_mae_db(freqs_hz, &raw_err, 3500.0, 16000.0);

    let bass = bass_mae.map(mae_to_bar).unwrap_or(0.0);
    let vocals = vocal_mae.map(mae_to_bar).unwrap_or(0.0);
    let treble = treble_mae.map(mae_to_bar).unwrap_or(0.0);
    let balance = match (bass_mae, treble_mae) {
        (Some(b), Some(t)) => mae_to_bar(0.5 * (b + t)),
        (Some(b), None) => mae_to_bar(b),
        (None, Some(t)) => mae_to_bar(t),
        (None, None) => 0.0,
    };

    // Clarity tracks absence of sharp local swings between adjacent bins
    let mut diff_sum = 0.0;
    let mut diff_cnt = 0usize;
    for i in 1..n {
        if freqs_hz[i] >= 120.0 && freqs_hz[i] <= 12000.0 {
            diff_sum += (raw_err[i] - raw_err[i - 1]).abs();
            diff_cnt += 1;
        }
    }
    let swing = if diff_cnt > 0 {
        diff_sum / diff_cnt as f64
    } else {
        0.0
    };
    let clarity = (100.0 - 22.0 * swing).clamp(0.0, 100.0);

    // Weight only bands that actually contain measured bins so unmeasured bass never scores 100.
    let mut w_sum = 0.0;
    let mut acc = 0.0;
    if bass_mae.is_some() {
        acc += 0.35 * bass;
        w_sum += 0.35;
    }
    if vocal_mae.is_some() {
        acc += 0.30 * vocals;
        w_sum += 0.30;
    }
    if bass_mae.is_some() || treble_mae.is_some() {
        acc += 0.20 * balance;
        w_sum += 0.20;
    }
    if diff_cnt > 0 {
        acc += 0.15 * clarity;
        w_sum += 0.15;
    }
    let score = if w_sum > 0.0 {
        (acc / w_sum).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let _ = treble;

    let quick_win = if bass_mae.is_some() && bass <= vocals && bass <= balance && bass <= clarity {
        let bass_bias = mean_err_band(freqs_hz, &raw_err, 35.0, 150.0);
        if bass_bias > 2.0 {
            QuickWin {
                title: "Pull speakers slightly forward".to_string(),
                action: "Slide both speakers 15 cm away from the front wall to calm heavy bass."
                    .to_string(),
                estimated_gain_points: ((100.0 - bass) * 0.35).clamp(2.0, 18.0),
            }
        } else {
            QuickWin {
                title: "Adjust your seat slightly".to_string(),
                action: "Try moving your chair 20 cm forward or back to bring missing deep bass back."
                    .to_string(),
                estimated_gain_points: ((100.0 - bass) * 0.30).clamp(2.0, 15.0),
            }
        }
    } else if vocals <= balance && vocals <= clarity {
        QuickWin {
            title: "Aim speakers toward your ears".to_string(),
            action: "Turn both speakers slightly inward so singers snap cleanly to the center."
                .to_string(),
            estimated_gain_points: ((100.0 - vocals) * 0.35).clamp(2.0, 14.0),
        }
    } else if clarity <= balance {
        QuickWin {
            title: "Soften nearby bounces".to_string(),
            action: "Place a rug or thick cushion between your speakers and seat for cleaner detail."
                .to_string(),
            estimated_gain_points: ((100.0 - clarity) * 0.30).clamp(2.0, 12.0),
        }
    } else {
        QuickWin {
            title: "Fine-tune your tone tilt".to_string(),
            action: "Use the quick Taste Check to balance warmth and sparkle to your ears."
                .to_string(),
            estimated_gain_points: ((100.0 - balance) * 0.25).clamp(1.0, 10.0),
        }
    };

    Ok(SoundScoreCard {
        score,
        bars: SoundScoreBars {
            bass,
            vocals,
            balance,
            clarity,
        },
        quick_win,
    })
}

fn mean_err_band(freqs: &[f64], err: &[f64], f_lo: f64, f_hi: f64) -> f64 {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for (&f, &e) in freqs.iter().zip(err.iter()) {
        if f >= f_lo && f <= f_hi {
            sum += e;
            cnt += 1;
        }
    }
    if cnt == 0 {
        0.0
    } else {
        sum / cnt as f64
    }
}

/// Physical tone-knob and subwoofer backplate plan for pure-analog / zero-DSP systems.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalogKnobPlan {
    /// Suggested amplifier Bass dial adjustment in dB (snapped to 1 dB detent notches).
    pub bass_notch_db: f64,
    /// Suggested amplifier Treble dial adjustment in dB (snapped to 1 dB detent notches).
    pub treble_notch_db: f64,
    /// Suggested subwoofer Gain dial adjustment in dB.
    pub sub_gain_db: f64,
    /// Suggested subwoofer Crossover dial frequency in Hz.
    pub sub_crossover_hz: f64,
    /// Suggested subwoofer Phase toggle (`0` or `180` degrees).
    pub sub_phase_deg: u16,
    /// Plain-language instruction string.
    pub summary: String,
}

/// Project broad measured error onto physical Bass/Treble notch adjustments + Sub tips.
pub fn solve_analog_knobs(
    freqs_hz: &[f64],
    mag_db: &[f64],
    target_db: &[f64],
) -> Result<AnalogKnobPlan, DspError> {
    let n = freqs_hz.len();
    if n == 0 || mag_db.len() != n || target_db.len() != n {
        return Err(DspError::InvalidInput(
            "freqs_hz, mag_db, and target_db must be non-empty with equal length".into(),
        ));
    }

    let mut err: Vec<f64> = mag_db
        .iter()
        .zip(target_db.iter())
        .map(|(&m, &t)| m - t)
        .collect();
    let mid_offset = mean_err_band(freqs_hz, &err, 400.0, 2000.0);
    for e in &mut err {
        *e -= mid_offset;
    }

    // Bass dial acts broadly below 200 Hz; Treble dial broadly above 2.5 kHz
    let bass_err = mean_err_band(freqs_hz, &err, 40.0, 200.0);
    let treble_err = mean_err_band(freqs_hz, &err, 2500.0, 14000.0);
    let sub_err = mean_err_band(freqs_hz, &err, 25.0, 80.0);
    let xover_err = mean_err_band(freqs_hz, &err, 65.0, 120.0);

    // Invert measured error and snap to 1 dB hardware detent notches within ±6 dB
    let bass_notch_db = (-bass_err).round().clamp(-6.0, 6.0);
    let treble_notch_db = (-treble_err).round().clamp(-6.0, 6.0);
    let sub_gain_db = (-sub_err).round().clamp(-9.0, 9.0);

    // If the 65–120 Hz handoff dips strongly, flip phase recommendation to 180°
    let sub_phase_deg = if xover_err < -4.0 { 180 } else { 0 };
    let sub_crossover_hz = if sub_err > 2.5 && xover_err < -1.0 {
        60.0
    } else if xover_err < -2.5 {
        95.0
    } else {
        80.0
    };

    let summary = format!(
        "Set Bass to {:+.0} dB, Treble to {:+.0} dB. On your sub: Gain {:+.0} dB, Crossover {:.0} Hz, Phase {}°.",
        bass_notch_db, treble_notch_db, sub_gain_db, sub_crossover_hz, sub_phase_deg
    );

    Ok(AnalogKnobPlan {
        bass_notch_db,
        treble_notch_db,
        sub_gain_db,
        sub_crossover_hz,
        sub_phase_deg,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jargon_guard_and_dictionary() {
        assert!(contains_banned_jargon("Adjust the Schroeder frequency"));
        assert!(contains_banned_jargon("Detected SBIR dip near wall"));
        assert!(contains_banned_jargon("Check minimum-phase response"));
        assert!(contains_banned_jargon("Apply FDW smoothing"));
        assert!(contains_banned_jargon("Real cepstrum split"));
        assert!(contains_banned_jargon("Flagged NMP null"));
        assert!(contains_banned_jargon("Inspect ETC spikes"));
        // Normal English words must not false-positive on short acronyms
        assert!(!contains_banned_jargon(
            "Slide your chair forward for smoother, warmer vocals."
        ));
        assert!(!contains_banned_jargon("Turn the first knob gently down."));

        assert!(translate_term("schroeder").is_some());
        assert!(translate_term("SBIR").is_some());
        assert!(translate_term("cepstrum").is_some());
        assert!(translate_term("nonexistent_term").is_none());
    }

    #[test]
    fn sound_score_card_contains_zero_banned_jargon() {
        let freqs: Vec<f64> = (0..64)
            .map(|i| 25.0 * (16000.0_f64 / 25.0).powf(i as f64 / 63.0))
            .collect();
        let target = vec![0.0; freqs.len()];
        let flat = vec![0.0; freqs.len()];
        let flat_card = compute_sound_score(&freqs, &flat, &target).unwrap();
        assert!(flat_card.score > 99.0);
        assert!(!contains_banned_jargon(&flat_card.quick_win.title));
        assert!(!contains_banned_jargon(&flat_card.quick_win.action));

        let boomy: Vec<f64> = freqs
            .iter()
            .map(|&f| if f < 140.0 { 8.0 } else { 0.0 })
            .collect();
        let boomy_card = compute_sound_score(&freqs, &boomy, &target).unwrap();
        assert!(boomy_card.score < flat_card.score);
        assert!(boomy_card.bars.bass < 50.0);
        assert!(!contains_banned_jargon(&boomy_card.quick_win.title));
        assert!(!contains_banned_jargon(&boomy_card.quick_win.action));
    }

    #[test]
    fn analog_knobs_project_broad_error() {
        let freqs: Vec<f64> = (0..64)
            .map(|i| 25.0 * (16000.0_f64 / 25.0).powf(i as f64 / 63.0))
            .collect();
        let target = vec![0.0; freqs.len()];
        let measured: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                if f < 180.0 {
                    3.0
                } else if f > 2500.0 {
                    -2.0
                } else {
                    0.0
                }
            })
            .collect();
        let plan = solve_analog_knobs(&freqs, &measured, &target).unwrap();
        assert!((plan.bass_notch_db - (-3.0)).abs() <= 1.0);
        assert!((plan.treble_notch_db - 2.0).abs() <= 1.0);
        assert_eq!(plan.sub_phase_deg, 0);
        assert!(!contains_banned_jargon(&plan.summary));

        let null_xover: Vec<f64> = freqs
            .iter()
            .map(|&f| if (65.0..=120.0).contains(&f) { -8.0 } else { 0.0 })
            .collect();
        let plan_flip = solve_analog_knobs(&freqs, &null_xover, &target).unwrap();
        assert_eq!(plan_flip.sub_phase_deg, 180);
    }

    #[test]
    fn partial_band_does_not_award_fake_100_bass() {
        let freqs: Vec<f64> = (0..64)
            .map(|i| 260.0 * (16000.0_f64 / 260.0).powf(i as f64 / 63.0))
            .collect();
        let target = vec![0.0; freqs.len()];
        let measured = vec![0.0; freqs.len()];
        let card = compute_sound_score(&freqs, &measured, &target).unwrap();
        assert_eq!(
            card.bars.bass, 0.0,
            "unmeasured bass below 260 Hz must report 0.0, not fake 100.0"
        );
        assert!(card.bars.vocals > 99.0);
        assert!(card.score > 99.0);
    }
}
