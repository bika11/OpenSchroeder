//! OpenSchroeder audio backend abstraction, RT safety helpers, and universal DRC exporters.
//!
//! Clean-room implementation (`MIT OR Apache-2.0`).

pub mod audio;
pub mod exporters;
pub mod live;
pub mod pipewire_apply;

pub use audio::{
    list_audio_devices, rt_howling_interlock_step, rt_sanitize_clamp_and_meter, AudioBackend,
    AudioDeviceInfo, CpalAudioBackend, IoError, VirtualBackendAdapter,
};
pub use exporters::{
    biquad_to_sos, export_all_targets, write_fir_wav_f32, CamillaDspExporter, EasyEffectsExporter,
    EqualizerApoExporter, MiniDspBiquadsExporter, PipeWireFilterChainExporter,
    PowerampJsonExporter, WaveletGraphicEqExporter, WiimPeqJsonExporter,
};
pub use live::{
    capture_pipewire_monitor_pair, generate_soft_pink_noise, run_cpal_duplex_capture,
    LiveCaptureBuffer, LiveProbePlayer, ProbeStatus,
};
pub use pipewire_apply::{
    apply_pipewire_correction, bypass_pipewire_correction, pipewire_correction_status,
    PipeWireApplyStatus,
};

#[cfg(test)]
mod tests {
    use super::*;
    use assert_no_alloc::assert_no_alloc;
    #[cfg(debug_assertions)]
    use assert_no_alloc::AllocDisabler;
    use hound::{SampleFormat, WavReader};
    use openschroeder_core::traits::ExportTarget;
    use openschroeder_core::types::{
        BiquadBand, BiquadKind, CanonicalChannelCorrection, CanonicalCorrection, ExportFormat,
    };
    use openschroeder_virtual_rig::PlantConfig;
    use serde_json::Value;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(debug_assertions)]
    #[global_allocator]
    static A: AllocDisabler = AllocDisabler;

    fn sample_correction(with_fir: bool) -> CanonicalCorrection {
        CanonicalCorrection {
            sample_rate: 48_000,
            preamp_db: -3.5,
            channels: vec![CanonicalChannelCorrection {
                channel: "L".to_string(),
                biquads: vec![
                    BiquadBand {
                        kind: BiquadKind::Peaking,
                        freq_hz: 66.0,
                        gain_db: -4.2,
                        q: 5.1,
                        enabled: true,
                    },
                    BiquadBand {
                        kind: BiquadKind::LowShelf,
                        freq_hz: 110.0,
                        gain_db: 2.0,
                        q: 0.707,
                        enabled: true,
                    },
                    BiquadBand {
                        kind: BiquadKind::HighShelf,
                        freq_hz: 8000.0,
                        gain_db: -1.5,
                        q: 0.707,
                        enabled: true,
                    },
                ],
                fir_taps: if with_fir {
                    Some((0..128).map(|i| if i == 64 { 0.9 } else { 0.001 }).collect())
                } else {
                    None
                },
                fir_sample_rate: 48_000,
                delay_ms: 0.0,
                invert_polarity: false,
            }],
            label: "LivingRoomTest".to_string(),
            estimated_headroom_loss_db: 3.5,
            max_pre_ring_db: -45.0,
            transient_crest_delta_db: 0.1,
        }
    }

    fn temp_wav(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "openschroeder_io_test_{label}_{}_{nanos}.wav",
            std::process::id()
        ))
    }

    #[test]
    fn list_audio_devices_is_headless_safe() {
        let devices = list_audio_devices();
        let backend = CpalAudioBackend::default();
        assert_eq!(backend.name(), "cpal");
        assert!(!backend.is_virtual());
        let listed = backend.list_devices().unwrap();
        assert!(
            devices.iter().all(|d| !d.name.is_empty()),
            "all enumerated devices must have non-empty names"
        );
        assert!(
            listed.iter().all(|d| !d.name.is_empty()),
            "all backend-listed devices must have non-empty names"
        );
    }

    #[test]
    fn virtual_backend_adapter_duplex_processes_samples() {
        let mut backend = VirtualBackendAdapter::new(PlantConfig::default());
        assert!(backend.is_virtual());
        assert_eq!(backend.name(), "virtual-rig");
        assert_eq!(backend.list_devices().unwrap().len(), 2);

        let mut tx = vec![0.0_f32; 512];
        tx[0] = 0.8;
        let mut rx = vec![0.0_f32; 512];
        let n = backend.process_duplex(&tx, &mut rx).unwrap();
        assert_eq!(n, 512);
        assert!(rx.iter().any(|&s| s.abs() > 0.1));
    }

    #[test]
    fn rt_callback_helpers_are_zero_alloc_and_trip_howling_under_30ms() {
        let input = [0.2_f32, 1.5, -1.8, f32::NAN, f32::INFINITY, -0.4];
        let mut output = [0.0_f32; 6];
        let mut peak = 0.0_f32;
        let mut clipped = false;

        let n = assert_no_alloc(|| {
            rt_sanitize_clamp_and_meter(&input, &mut output, 1.0, &mut peak, &mut clipped)
        });
        assert_eq!(n, 6);
        assert!(clipped);
        assert!((peak - 1.0).abs() < 1e-6);
        assert_eq!(output[1], 1.0);
        assert_eq!(output[2], -1.0);
        assert_eq!(output[3], 0.0);
        assert_eq!(output[4], 1.0);

        // Howling interlock: 256-sample blocks at 48 kHz; trip at 1200 samples (25 ms < 30 ms).
        let loud = [0.9_f32; 256];
        let mut sustained = 0_usize;
        let trip_samples = 1200; // 25 ms @ 48 kHz
        let tripped = assert_no_alloc(|| {
            let mut fired = false;
            for _ in 0..5 {
                if rt_howling_interlock_step(&loud, 0.7, &mut sustained, trip_samples) {
                    fired = true;
                }
            }
            fired
        });
        assert!(tripped, "howling interlock must trip in <= 26.7 ms");
        assert!(sustained >= trip_samples);
    }

    #[test]
    fn all_8_exporters_produce_valid_artifacts() {
        let corr = sample_correction(false);
        let artifacts = export_all_targets(&corr).unwrap();
        assert_eq!(artifacts.len(), 8);

        // 1. Equalizer APO
        let apo = EqualizerApoExporter.export(&corr).unwrap();
        assert_eq!(apo.format, ExportFormat::EqualizerApoTxt);
        assert!(apo.content.contains("Preamp: -3.50 dB"));
        assert!(apo.content.contains("Filter 1: ON PK Fc 66.00 Hz Gain -4.20 dB Q 5.100"));
        assert!(apo.content.contains("Filter 2: ON LSC"));
        assert!(apo.content.contains("Filter 3: ON HSC"));

        // 2. PipeWire filter-chain
        let pw = PipeWireFilterChainExporter.export(&corr).unwrap();
        assert_eq!(pw.format, ExportFormat::PipeWireFilterChain);
        assert!(pw.content.contains("libpipewire-module-filter-chain"));
        assert!(pw.content.contains("bq_peaking"));
        assert!(pw.content.contains("bq_lowshelf"));
        assert!(pw.content.contains("bq_highshelf"));

        // 3. EasyEffects JSON
        let ee = EasyEffectsExporter.export(&corr).unwrap();
        assert_eq!(ee.format, ExportFormat::EasyEffectsPreset);
        let ee_json: Value = serde_json::from_str(&ee.content).unwrap();
        assert_eq!(ee_json["output"]["equalizer#0"]["num-bands"], 3);
        assert_eq!(ee_json["output"]["equalizer#0"]["input-gain"], -3.5);

        // 4. CamillaDSP YAML
        let cam = CamillaDspExporter.export(&corr).unwrap();
        assert_eq!(cam.format, ExportFormat::CamillaDspYaml);
        assert!(cam.content.contains("devices:"));
        assert!(cam.content.contains("filters:"));
        assert!(cam.content.contains("pipeline:"));
        assert!(cam.content.contains("type: Peaking"));
        assert!(cam.content.contains("type: Lowshelf"));
        assert!(cam.content.contains("type: Highshelf"));

        // 5. Wavelet 127-band GraphicEQ
        let wav_eq = WaveletGraphicEqExporter.export(&corr).unwrap();
        assert_eq!(wav_eq.format, ExportFormat::WaveletGraphicEq);
        let body = wav_eq.content.trim().strip_prefix("GraphicEQ: ").unwrap();
        let bands: Vec<&str> = body.split("; ").collect();
        assert_eq!(bands.len(), 127, "Wavelet GraphicEQ must contain exactly 127 bands");
        // Verify dip near 66 Hz (~ -4.2 dB + -3.5 dB preamp + low shelf boost)
        let dip_band = bands
            .iter()
            .filter_map(|s| {
                let mut parts = s.split_whitespace();
                let f: f64 = parts.next()?.parse().ok()?;
                let g: f64 = parts.next()?.parse().ok()?;
                Some((f, g))
            })
            .min_by(|a, b| (a.0 - 66.0).abs().partial_cmp(&(b.0 - 66.0).abs()).unwrap())
            .unwrap();
        assert!(dip_band.1 < -4.0, "expected notch near 66 Hz, got {dip_band:?}");

        // 6. Poweramp JSON
        let pa = PowerampJsonExporter.export(&corr).unwrap();
        assert_eq!(pa.format, ExportFormat::PowerampJson);
        let pa_json: Value = serde_json::from_str(&pa.content).unwrap();
        assert_eq!(pa_json[0]["parametric"], true);
        assert_eq!(pa_json[0]["bands"].as_array().unwrap().len(), 3);

        // 7. miniDSP biquads
        let mdsp = MiniDspBiquadsExporter.export(&corr).unwrap();
        assert_eq!(mdsp.format, ExportFormat::MiniDspBiquads);
        assert!(mdsp.content.contains("biquad1,"));
        assert!(mdsp.content.contains("b0="));
        assert!(mdsp.content.contains("a2="));
        assert!(mdsp.content.contains("biquad3,"));

        // 8. WiiM 10-band JSON
        let wiim = WiimPeqJsonExporter.export(&corr).unwrap();
        assert_eq!(wiim.format, ExportFormat::WiimPeqJson);
        let wiim_json: Value = serde_json::from_str(&wiim.content).unwrap();
        assert_eq!(wiim_json["max_bands"], 10);
        assert_eq!(wiim_json["bands"].as_array().unwrap().len(), 10);
        assert_eq!(wiim_json["bands"][0]["enabled"], true);
        assert_eq!(wiim_json["bands"][9]["enabled"], false);
    }

    #[test]
    fn fir_wav_references_emitted_when_taps_present() {
        let corr = sample_correction(true);
        let apo = EqualizerApoExporter.export(&corr).unwrap();
        assert!(apo.content.contains("Convolution: L_fir.wav"));

        let pw = PipeWireFilterChainExporter.export(&corr).unwrap();
        assert!(pw.content.contains("label = convolver"));
        assert!(pw.content.contains("L_fir.wav"));

        let cam = CamillaDspExporter.export(&corr).unwrap();
        assert!(cam.content.contains("type: Conv"));
        assert!(cam.content.contains("filename: \"L_fir.wav\""));

        let ee = EasyEffectsExporter.export(&corr).unwrap();
        let ee_json: Value = serde_json::from_str(&ee.content).unwrap();
        assert_eq!(ee_json["output"]["convolver#0"]["kernel-name"], "L_fir.wav");
    }

    #[test]
    fn write_fir_wav_f32_roundtrips_cleanly() {
        let taps: Vec<f64> = (0..256)
            .map(|i| {
                let x = i as f64 - 128.0;
                (-x * x / 400.0).exp() * 0.5
            })
            .collect();
        let path = temp_wav("fir");
        write_fir_wav_f32(&path, &taps, 48_000).unwrap();

        let mut reader = WavReader::open(&path).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 48_000);
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.bits_per_sample, 32);
        assert_eq!(spec.sample_format, SampleFormat::Float);
        let read_back: Vec<f64> = reader.samples::<f32>().map(|s| s.unwrap() as f64).collect();
        assert_eq!(read_back.len(), taps.len());

        let sig_pow: f64 = taps.iter().map(|s| s * s).sum();
        let err_pow: f64 = taps
            .iter()
            .zip(read_back.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let snr_db = 10.0 * (sig_pow / err_pow.max(1e-30)).log10();
        assert!(snr_db > 120.0, "FIR WAV SNR {snr_db:.2} dB must exceed 120 dB");

        let _ = fs::remove_file(path);
    }

    #[test]
    fn pipewire_apply_status_and_bypass_roundtrip_in_temp_dir() {
        struct EnvGuard {
            base: PathBuf,
            old_pw: Option<std::ffi::OsString>,
            old_data: Option<std::ffi::OsString>,
        }
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                match &self.old_pw {
                    Some(v) => std::env::set_var("OPENSCHROEDER_PW_CONFIG_DIR", v),
                    None => std::env::remove_var("OPENSCHROEDER_PW_CONFIG_DIR"),
                }
                match &self.old_data {
                    Some(v) => std::env::set_var("OPENSCHROEDER_DATA_DIR", v),
                    None => std::env::remove_var("OPENSCHROEDER_DATA_DIR"),
                }
                let _ = fs::remove_dir_all(&self.base);
            }
        }

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "openschroeder_pw_apply_test_{}_{nanos}",
            std::process::id()
        ));
        let pw_dir = base.join("pipewire.conf.d");
        let data_dir = base.join("data");

        let _guard = EnvGuard {
            base: base.clone(),
            old_pw: std::env::var_os("OPENSCHROEDER_PW_CONFIG_DIR"),
            old_data: std::env::var_os("OPENSCHROEDER_DATA_DIR"),
        };

        std::env::set_var("OPENSCHROEDER_PW_CONFIG_DIR", &pw_dir);
        std::env::set_var("OPENSCHROEDER_DATA_DIR", &data_dir);

        let corr = sample_correction(false);
        let applied = apply_pipewire_correction(&corr).unwrap();
        assert!(applied.applied);
        assert_eq!(applied.band_count, 3);
        assert!((applied.preamp_db - (-3.5)).abs() < 1e-6);

        let conf = fs::read_to_string(&applied.conf_path).unwrap();
        assert!(conf.contains("libpipewire-module-parametric-equalizer"));
        assert!(conf.contains("equalizer.filepath"));
        assert!(conf.contains("openschroeder_eq.txt"));
        assert!(conf.contains("effect_input.openschroeder"));
        assert!(conf.contains("effect_output.openschroeder"));

        let eq = fs::read_to_string(&applied.eq_path).unwrap();
        assert!(eq.contains("Preamp: -3.50 dB"));
        assert!(eq.contains("Filter 1: ON PK Fc 66.00 Hz Gain -4.20 dB Q 5.100"));

        let status = pipewire_correction_status();
        assert!(status.applied);
        assert_eq!(status.conf_path, applied.conf_path);
        assert_eq!(status.eq_path, applied.eq_path);
        assert_eq!(status.band_count, 3);
        assert!((status.preamp_db - (-3.5)).abs() < 1e-6);

        let bypassed = bypass_pipewire_correction().unwrap();
        assert!(!bypassed.applied);
        assert!(!PathBuf::from(&bypassed.conf_path).exists());

        let status_after = pipewire_correction_status();
        assert!(!status_after.applied);

        // Second bypass must be cleanly idempotent.
        let bypassed_again = bypass_pipewire_correction().unwrap();
        assert!(!bypassed_again.applied);
    }

    #[test]
    fn cpal_duplex_capture_rejects_nonexistent_device_gracefully() {
        let probe = vec![0.0_f32; 256];
        let err = run_cpal_duplex_capture(
            &probe,
            48_000,
            Some("__openschroeder_nonexistent_device_xyz__"),
            None,
        )
        .expect_err("nonexistent device must fail with DeviceUnavailable");

        assert!(
            matches!(err, IoError::DeviceUnavailable(_)),
            "expected IoError::DeviceUnavailable, got {err:?}"
        );
    }

    #[test]
    fn soft_pink_noise_is_bounded_faded_and_pink_tilted() {
        let fs = 48_000_u32;
        let samples = generate_soft_pink_noise(fs, 2.0, 0.08);
        assert_eq!(samples.len(), 96_000);

        let peak = samples.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(peak <= 0.35, "pink noise peak {peak} exceeded safety clamp 0.35");
        assert!(samples[0].abs() < 0.01, "start fade must start near zero");
        assert!(samples[samples.len() - 1].abs() < 0.01, "end fade must end near zero");

        // Compare low-pass smoothed energy vs first-difference (high-frequency) energy.
        let mut lp = 0.0_f64;
        let mut low_e = 0.0_f64;
        let mut high_e = 0.0_f64;
        let alpha = 0.05;
        let mut prev = 0.0_f64;
        for &s in &samples[9600..samples.len() - 9600] {
            let x = s as f64;
            lp += alpha * (x - lp);
            let hp = x - prev;
            prev = x;
            low_e += lp * lp;
            high_e += hp * hp;
        }
        assert!(
            low_e > high_e * 1.2,
            "pink noise should carry more low-band ({low_e:.4}) than high-band ({high_e:.4}) energy"
        );
    }

    #[test]
    fn live_probe_player_stop_is_idempotent() {
        let player = LiveProbePlayer::new();
        assert!(!player.is_playing());
        player.stop();
        player.stop();
        assert!(!player.is_playing());
    }
}
