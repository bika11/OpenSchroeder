//! Universal room-correction exporters implementing `openschroeder_core::traits::ExportTarget`.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use hound::{SampleFormat, WavSpec, WavWriter};
use openschroeder_core::traits::ExportTarget;
use openschroeder_core::types::{
    BiquadBand, BiquadKind, CanonicalChannelCorrection, CanonicalCorrection, DspError,
    ExportArtifact, ExportFormat, SosCoeffs,
};
use serde_json::{json, Value};

use crate::audio::IoError;

/// Write FIR filter taps as a 32-bit IEEE float mono WAV file using `hound`.
pub fn write_fir_wav_f32(
    path: impl AsRef<Path>,
    taps: &[f64],
    sample_rate: u32,
) -> Result<PathBuf, IoError> {
    if sample_rate == 0 {
        return Err(IoError::InvalidArgument(
            "sample_rate must be > 0".to_string(),
        ));
    }
    if taps.is_empty() {
        return Err(IoError::InvalidArgument(
            "FIR taps slice must not be empty".to_string(),
        ));
    }
    if taps.iter().any(|t| !t.is_finite()) {
        return Err(IoError::InvalidArgument(
            "FIR taps contain non-finite (NaN/Inf) value".to_string(),
        ));
    }

    let out_path = path.as_ref().to_path_buf();
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let file = File::create(&out_path)?;
    let mut writer = WavWriter::new(file, spec)?;
    for &t in taps {
        writer.write_sample(t as f32)?;
    }
    writer.finalize()?;
    Ok(out_path)
}

/// Compute normalized RBJ second-order section coefficients (`a0 = 1.0`).
pub fn biquad_to_sos(band: &BiquadBand, sample_rate: u32) -> SosCoeffs {
    if !band.enabled || sample_rate == 0 {
        return SosCoeffs {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };
    }

    let fs = sample_rate as f64;
    let f0 = band.freq_hz.clamp(1.0, fs * 0.49);
    let q = band.q.max(0.05);
    let w0 = 2.0 * PI * f0 / fs;
    let cos_w = w0.cos();
    let sin_w = w0.sin();
    let alpha = sin_w / (2.0 * q);
    let a = 10.0_f64.powf(band.gain_db / 40.0);

    let (b0, b1, b2, a0, a1, a2) = match band.kind {
        BiquadKind::Peaking => (
            1.0 + alpha * a,
            -2.0 * cos_w,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * cos_w,
            1.0 - alpha / a,
        ),
        BiquadKind::LowShelf => {
            let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
            (
                a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w),
                a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha),
                (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha,
                -2.0 * ((a - 1.0) + (a + 1.0) * cos_w),
                (a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha,
            )
        }
        BiquadKind::HighShelf => {
            let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
            (
                a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w),
                a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha),
                (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha,
                2.0 * ((a - 1.0) - (a + 1.0) * cos_w),
                (a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha,
            )
        }
        BiquadKind::AllPass1 => {
            let t = (PI * f0 / fs).tan();
            let c = (t - 1.0) / (t + 1.0);
            (c, 1.0, 0.0, 1.0, c, 0.0)
        }
        BiquadKind::AllPass2 => (
            1.0 - alpha,
            -2.0 * cos_w,
            1.0 + alpha,
            1.0 + alpha,
            -2.0 * cos_w,
            1.0 - alpha,
        ),
    };

    SosCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// Evaluate exact cascaded SOS magnitude response in dB at `freq_hz`.
fn evaluate_channel_mag_db(
    channel: &CanonicalChannelCorrection,
    preamp_db: f64,
    sample_rate: u32,
    freq_hz: f64,
) -> f64 {
    let w = 2.0 * PI * freq_hz / sample_rate.max(1) as f64;
    let cw1 = w.cos();
    let sw1 = -w.sin();
    let cw2 = (2.0 * w).cos();
    let sw2 = -(2.0 * w).sin();

    let mut total_db = preamp_db;
    for band in &channel.biquads {
        if !band.enabled {
            continue;
        }
        let s = biquad_to_sos(band, sample_rate);
        let num_re = s.b0 + s.b1 * cw1 + s.b2 * cw2;
        let num_im = s.b1 * sw1 + s.b2 * sw2;
        let den_re = 1.0 + s.a1 * cw1 + s.a2 * cw2;
        let den_im = s.a1 * sw1 + s.a2 * sw2;
        let num_sq = num_re * num_re + num_im * num_im;
        let den_sq = (den_re * den_re + den_im * den_im).max(1e-24);
        total_db += 10.0 * (num_sq / den_sq).max(1e-24).log10();
    }
    total_db
}

fn validate_correction(correction: &CanonicalCorrection) -> Result<(), DspError> {
    if correction.sample_rate == 0 {
        return Err(DspError::InvalidInput(
            "correction sample_rate must be > 0".to_string(),
        ));
    }
    if correction.channels.is_empty() {
        return Err(DspError::InvalidInput(
            "correction must contain at least one channel".to_string(),
        ));
    }
    Ok(())
}

fn safe_channel_slug(ch: &str) -> String {
    ch.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn fir_wav_filename(ch: &str) -> String {
    format!("{}_fir.wav", safe_channel_slug(ch))
}

fn db_to_linear(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

/// 1. Equalizer APO (`equalizer_apo.txt`) exporter.
pub struct EqualizerApoExporter;

impl ExportTarget for EqualizerApoExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::EqualizerApoTxt
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let mut out = String::new();
        let _ = writeln!(out, "# OpenSchroeder Equalizer APO Preset");
        let _ = writeln!(out, "# Profile: {}", correction.label);
        let _ = writeln!(out, "# SampleRate: {} Hz", correction.sample_rate);
        let _ = writeln!(out, "Preamp: {:.2} dB", correction.preamp_db);

        let multi = correction.channels.len() > 1;
        for ch in &correction.channels {
            if multi {
                let _ = writeln!(out, "Channel: {}", ch.channel);
            }
            for (idx, band) in ch.biquads.iter().enumerate() {
                let state = if band.enabled { "ON" } else { "OFF" };
                let kind = match band.kind {
                    BiquadKind::Peaking => "PK",
                    BiquadKind::LowShelf => "LSC",
                    BiquadKind::HighShelf => "HSC",
                    BiquadKind::AllPass1 | BiquadKind::AllPass2 => "AP",
                };
                let _ = writeln!(
                    out,
                    "Filter {}: {} {} Fc {:.2} Hz Gain {:.2} dB Q {:.3}",
                    idx + 1,
                    state,
                    kind,
                    band.freq_hz,
                    band.gain_db,
                    band.q
                );
            }
            if ch.fir_taps.is_some() {
                let _ = writeln!(out, "Convolution: {}", fir_wav_filename(&ch.channel));
            }
        }

        Ok(ExportArtifact {
            format: self.format(),
            filename: "equalizer_apo.txt".to_string(),
            content: out,
        })
    }
}

/// 2. PipeWire `libpipewire-module-filter-chain` exporter.
pub struct PipeWireFilterChainExporter;

impl ExportTarget for PipeWireFilterChainExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::PipeWireFilterChain
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let ch = &correction.channels[0];
        let mut nodes = String::new();
        let mut links = Vec::new();
        // Preamp gain node
        let preamp_lin = db_to_linear(correction.preamp_db);
        let _ = writeln!(
            nodes,
            "                    {{ type = builtin name = preamp label = linear control = {{ \"Mult\" = {preamp_lin:.6} \"Add\" = 0.0 }} }}"
        );
        let mut prev_node = "preamp".to_string();

        for (i, band) in ch.biquads.iter().enumerate() {
            if !band.enabled {
                continue;
            }
            let node_name = format!("eq_{}", i + 1);
            let label = match band.kind {
                BiquadKind::Peaking => "bq_peaking",
                BiquadKind::LowShelf => "bq_lowshelf",
                BiquadKind::HighShelf => "bq_highshelf",
                BiquadKind::AllPass1 | BiquadKind::AllPass2 => "bq_allpass",
            };
            let _ = writeln!(
                nodes,
                "                    {{ type = builtin name = {node_name} label = {label} control = {{ \"Freq\" = {:.2} \"Q\" = {:.3} \"Gain\" = {:.2} }} }}",
                band.freq_hz, band.q, band.gain_db
            );
            links.push(format!(
                "                    {{ output = \"{prev_node}:Out\" input = \"{node_name}:In\" }}"
            ));
            prev_node = node_name;
        }

        if ch.fir_taps.is_some() {
            let wav = fir_wav_filename(&ch.channel);
            let _ = writeln!(
                nodes,
                "                    {{ type = builtin name = conv_0 label = convolver config = {{ filename = \"{wav}\" channel = 0 }} }}"
            );
            links.push(format!(
                "                    {{ output = \"{prev_node}:Out\" input = \"conv_0:In\" }}"
            ));
        }

        let links_str = links.join("\n");
        let content = format!(
            "# OpenSchroeder PipeWire filter-chain ({})\n\
context.modules = [\n\
    {{ name = libpipewire-module-filter-chain\n\
        args = {{\n\
            node.description = \"OpenSchroeder DRC ({})\"\n\
            media.name       = \"OpenSchroeder DRC\"\n\
            filter.graph = {{\n\
                nodes = [\n\
{nodes}                ]\n\
                links = [\n\
{links_str}\n\
                ]\n\
            }}\n\
            audio.rate = {}\n\
            capture.props = {{\n\
                node.name = \"effect_input.openschroeder\"\n\
                media.class = Audio/Sink\n\
            }}\n\
            playback.props = {{\n\
                node.name = \"effect_output.openschroeder\"\n\
                node.passive = true\n\
            }}\n\
        }}\n\
    }}\n\
]\n",
            correction.label, correction.label, correction.sample_rate
        );

        Ok(ExportArtifact {
            format: self.format(),
            filename: "filter-chain.conf".to_string(),
            content,
        })
    }
}

/// 3. EasyEffects JSON preset exporter.
pub struct EasyEffectsExporter;

impl ExportTarget for EasyEffectsExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::EasyEffectsPreset
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let ch = &correction.channels[0];
        let mut bands_obj = serde_json::Map::new();
        for (i, b) in ch.biquads.iter().enumerate() {
            let btype = match b.kind {
                BiquadKind::Peaking => "Bell",
                BiquadKind::LowShelf => "Lo-shelf",
                BiquadKind::HighShelf => "Hi-shelf",
                BiquadKind::AllPass1 | BiquadKind::AllPass2 => "Allpass",
            };
            bands_obj.insert(
                format!("band{i}"),
                json!({
                    "frequency": b.freq_hz,
                    "gain": b.gain_db,
                    "mode": "RLC (BT)",
                    "mute": !b.enabled,
                    "q": b.q,
                    "slope": "x1",
                    "solo": false,
                    "type": btype,
                }),
            );
        }

        let mut output_obj = serde_json::Map::new();
        let mut plugins_order = vec!["equalizer#0"];
        output_obj.insert(
            "equalizer#0".to_string(),
            json!({
                "balance": 0.0,
                "bypass": false,
                "input-gain": correction.preamp_db,
                "left": Value::Object(bands_obj.clone()),
                "right": Value::Object(bands_obj),
                "mode": "IIR",
                "num-bands": ch.biquads.len(),
                "output-gain": 0.0,
                "pitch-left": 0.0,
                "pitch-right": 0.0,
                "split-channels": false,
            }),
        );

        if ch.fir_taps.is_some() {
            plugins_order.push("convolver#0");
            output_obj.insert(
                "convolver#0".to_string(),
                json!({
                    "bypass": false,
                    "input-gain": 0.0,
                    "kernel-name": fir_wav_filename(&ch.channel),
                    "output-gain": 0.0,
                }),
            );
        }
        output_obj.insert("plugins_order".to_string(), json!(plugins_order));

        let root = json!({
            "output": Value::Object(output_obj),
        });
        let content = serde_json::to_string_pretty(&root)
            .map_err(|e| DspError::SolverFailed(e.to_string()))?
            + "\n";

        Ok(ExportArtifact {
            format: self.format(),
            filename: "easyeffects_preset.json".to_string(),
            content,
        })
    }
}

/// 4. CamillaDSP YAML configuration exporter.
pub struct CamillaDspExporter;

impl ExportTarget for CamillaDspExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::CamillaDspYaml
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let mut out = String::new();
        let _ = writeln!(out, "devices:");
        let _ = writeln!(out, "  samplerate: {}", correction.sample_rate);
        let _ = writeln!(out, "  chunksize: 1024");
        let _ = writeln!(out, "  capture:");
        let _ = writeln!(out, "    type: Stdin");
        let _ = writeln!(out, "    channels: {}", correction.channels.len());
        let _ = writeln!(out, "    format: F32LE");
        let _ = writeln!(out, "  playback:");
        let _ = writeln!(out, "    type: Stdout");
        let _ = writeln!(out, "    channels: {}", correction.channels.len());
        let _ = writeln!(out, "    format: F32LE");
        let _ = writeln!(out, "filters:");
        let _ = writeln!(out, "  preamp_gain:");
        let _ = writeln!(out, "    type: Gain");
        let _ = writeln!(out, "    parameters:");
        let _ = writeln!(out, "      gain: {:.3}", correction.preamp_db);
        let _ = writeln!(out, "      inverted: false");
        let _ = writeln!(out, "      scale: dB");

        let mut pipeline_entries = Vec::new();
        for (ch_idx, ch) in correction.channels.iter().enumerate() {
            let slug = safe_channel_slug(&ch.channel);
            let mut names = vec!["preamp_gain".to_string()];

            for (bi, b) in ch.biquads.iter().enumerate() {
                if !b.enabled {
                    continue;
                }
                let fname = format!("bq_{slug}_{}", bi + 1);
                let _ = writeln!(out, "  {fname}:");
                let _ = writeln!(out, "    type: Biquad");
                let _ = writeln!(out, "    parameters:");
                match b.kind {
                    BiquadKind::Peaking => {
                        let _ = writeln!(out, "      type: Peaking");
                        let _ = writeln!(out, "      freq: {:.2}", b.freq_hz);
                        let _ = writeln!(out, "      gain: {:.3}", b.gain_db);
                        let _ = writeln!(out, "      q: {:.4}", b.q);
                    }
                    BiquadKind::LowShelf => {
                        let _ = writeln!(out, "      type: Lowshelf");
                        let _ = writeln!(out, "      freq: {:.2}", b.freq_hz);
                        let _ = writeln!(out, "      gain: {:.3}", b.gain_db);
                        let _ = writeln!(out, "      q: {:.4}", b.q);
                    }
                    BiquadKind::HighShelf => {
                        let _ = writeln!(out, "      type: Highshelf");
                        let _ = writeln!(out, "      freq: {:.2}", b.freq_hz);
                        let _ = writeln!(out, "      gain: {:.3}", b.gain_db);
                        let _ = writeln!(out, "      q: {:.4}", b.q);
                    }
                    BiquadKind::AllPass1 | BiquadKind::AllPass2 => {
                        let _ = writeln!(out, "      type: Allpass");
                        let _ = writeln!(out, "      freq: {:.2}", b.freq_hz);
                        let _ = writeln!(out, "      q: {:.4}", b.q);
                    }
                }
                names.push(fname);
            }

            if ch.fir_taps.is_some() {
                let cname = format!("conv_{slug}");
                let wav = fir_wav_filename(&ch.channel);
                let _ = writeln!(out, "  {cname}:");
                let _ = writeln!(out, "    type: Conv");
                let _ = writeln!(out, "    parameters:");
                let _ = writeln!(out, "      type: Wav");
                let _ = writeln!(out, "      filename: \"{wav}\"");
                names.push(cname);
            }

            pipeline_entries.push((ch_idx, names));
        }

        let _ = writeln!(out, "pipeline:");
        for (ch_idx, names) in pipeline_entries {
            let _ = writeln!(out, "  - type: Filter");
            let _ = writeln!(out, "    channels: [{ch_idx}]");
            let _ = writeln!(out, "    names:");
            for name in names {
                let _ = writeln!(out, "      - {name}");
            }
        }

        Ok(ExportArtifact {
            format: self.format(),
            filename: "camilladsp.yml".to_string(),
            content: out,
        })
    }
}

/// 5. Wavelet 127-band `GraphicEQ:` string exporter.
pub struct WaveletGraphicEqExporter;

impl ExportTarget for WaveletGraphicEqExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::WaveletGraphicEq
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let ch = &correction.channels[0];
        let n_bands = 127_usize;
        let f_min = 20.0_f64;
        let f_max = 20_000.0_f64;
        let ratio = (f_max / f_min).ln();

        let mut pairs = Vec::with_capacity(n_bands);
        for i in 0..n_bands {
            let t = i as f64 / (n_bands - 1) as f64;
            let f = f_min * (ratio * t).exp();
            let g = evaluate_channel_mag_db(ch, correction.preamp_db, correction.sample_rate, f);
            pairs.push(format!("{f:.1} {g:.2}"));
        }

        let content = format!("GraphicEQ: {}\n", pairs.join("; "));
        Ok(ExportArtifact {
            format: self.format(),
            filename: "wavelet_graphiceq.txt".to_string(),
            content,
        })
    }
}

/// 6. Poweramp Equalizer JSON preset exporter.
pub struct PowerampJsonExporter;

impl ExportTarget for PowerampJsonExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::PowerampJson
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let ch = &correction.channels[0];
        let bands: Vec<Value> = ch
            .biquads
            .iter()
            .filter(|b| b.enabled)
            .map(|b| {
                // Poweramp band type IDs: 0=lowpass, 1=highpass, 2=bandpass, 3=peaking, 4=lowshelf, 5=highshelf
                let type_id = match b.kind {
                    BiquadKind::Peaking => 3,
                    BiquadKind::LowShelf => 4,
                    BiquadKind::HighShelf => 5,
                    BiquadKind::AllPass1 | BiquadKind::AllPass2 => 3,
                };
                json!({
                    "type": type_id,
                    "channels": 0,
                    "frequency": b.freq_hz,
                    "q": b.q,
                    "gain": b.gain_db,
                    "color": -1,
                })
            })
            .collect();

        let root = json!([{
            "name": correction.label,
            "preamp": correction.preamp_db,
            "parametric": true,
            "bands": bands,
        }]);
        let content = serde_json::to_string_pretty(&root)
            .map_err(|e| DspError::SolverFailed(e.to_string()))?
            + "\n";

        Ok(ExportArtifact {
            format: self.format(),
            filename: "poweramp_preset.json".to_string(),
            content,
        })
    }
}

/// 7. miniDSP custom biquad text exporter.
///
/// Uses miniDSP feedback sign convention (`a1_mdsp = -a1`, `a2_mdsp = -a2`).
pub struct MiniDspBiquadsExporter;

impl ExportTarget for MiniDspBiquadsExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::MiniDspBiquads
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# OpenSchroeder miniDSP Biquads ({}, {} Hz, preamp {:.2} dB)",
            correction.label, correction.sample_rate, correction.preamp_db
        );
        let _ = writeln!(out, "# Note: miniDSP convention uses negated a1/a2 coefficients");

        let multi = correction.channels.len() > 1;
        for ch in &correction.channels {
            if multi {
                let _ = writeln!(out, "# Channel: {}", ch.channel);
            }
            for (idx, band) in ch.biquads.iter().filter(|b| b.enabled).enumerate() {
                let sos = biquad_to_sos(band, correction.sample_rate);
                let _ = writeln!(out, "biquad{},", idx + 1);
                let _ = writeln!(out, "b0={:.16},", sos.b0);
                let _ = writeln!(out, "b1={:.16},", sos.b1);
                let _ = writeln!(out, "b2={:.16},", sos.b2);
                let _ = writeln!(out, "a1={:.16},", -sos.a1);
                let _ = writeln!(out, "a2={:.16},", -sos.a2);
            }
        }

        Ok(ExportArtifact {
            format: self.format(),
            filename: "minidsp_biquads.txt".to_string(),
            content: out,
        })
    }
}

/// 8. WiiM 10-band PEQ JSON payload exporter.
pub struct WiimPeqJsonExporter;

impl ExportTarget for WiimPeqJsonExporter {
    fn format(&self) -> ExportFormat {
        ExportFormat::WiimPeqJson
    }

    fn export(&self, correction: &CanonicalCorrection) -> Result<ExportArtifact, DspError> {
        validate_correction(correction)?;
        let ch = &correction.channels[0];
        let mut bands = Vec::with_capacity(10);
        for (idx, b) in ch.biquads.iter().filter(|b| b.enabled).take(10).enumerate() {
            let btype = match b.kind {
                BiquadKind::Peaking => "PK",
                BiquadKind::LowShelf => "LS",
                BiquadKind::HighShelf => "HS",
                BiquadKind::AllPass1 | BiquadKind::AllPass2 => "AP",
            };
            bands.push(json!({
                "index": idx + 1,
                "enabled": true,
                "type": btype,
                "freq_hz": b.freq_hz,
                "gain_db": b.gain_db,
                "q": b.q,
            }));
        }
        while bands.len() < 10 {
            let idx = bands.len() + 1;
            bands.push(json!({
                "index": idx,
                "enabled": false,
                "type": "PK",
                "freq_hz": 1000.0,
                "gain_db": 0.0,
                "q": 1.0,
            }));
        }

        let root = json!({
            "name": correction.label,
            "sample_rate": correction.sample_rate,
            "preamp_db": correction.preamp_db,
            "max_bands": 10,
            "bands": bands,
        });
        let content = serde_json::to_string_pretty(&root)
            .map_err(|e| DspError::SolverFailed(e.to_string()))?
            + "\n";

        Ok(ExportArtifact {
            format: self.format(),
            filename: "wiim_peq.json".to_string(),
            content,
        })
    }
}

/// Export a canonical correction to all 8 supported targets in a single call.
pub fn export_all_targets(correction: &CanonicalCorrection) -> Result<Vec<ExportArtifact>, DspError> {
    let exporters: [&dyn ExportTarget; 8] = [
        &EqualizerApoExporter,
        &PipeWireFilterChainExporter,
        &EasyEffectsExporter,
        &CamillaDspExporter,
        &WaveletGraphicEqExporter,
        &PowerampJsonExporter,
        &MiniDspBiquadsExporter,
        &WiimPeqJsonExporter,
    ];
    exporters.iter().map(|e| e.export(correction)).collect()
}
