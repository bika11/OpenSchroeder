//! Audio backend abstraction, headless-safe `cpal` device discovery, and RT safety helpers.

use cpal::traits::{DeviceTrait, HostTrait};
use openschroeder_virtual_rig::{AcousticPlant, PlantConfig};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors emitted by audio device I/O or WAV writing.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    #[error("audio device unavailable: {0}")]
    DeviceUnavailable(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// Summary of an audio input or output endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_input: bool,
    pub is_output: bool,
    pub default_sample_rate: Option<u32>,
}

/// Unified duplex audio backend implemented by `cpal` hardware and `virtual-rig` testbench.
pub trait AudioBackend: Send {
    fn name(&self) -> &'static str;
    fn sample_rate(&self) -> u32;
    fn is_virtual(&self) -> bool;
    fn list_devices(&self) -> Result<Vec<AudioDeviceInfo>, IoError>;
    fn process_duplex(&mut self, tx: &[f32], rx: &mut [f32]) -> Result<usize, IoError>;
}

/// Enumerate system audio devices via `cpal`, returning an empty list gracefully in headless CI.
pub fn list_audio_devices() -> Vec<AudioDeviceInfo> {
    let host = cpal::default_host();
    let mut devices = Vec::new();

    if let Ok(inputs) = host.input_devices() {
        for dev in inputs {
            let name = dev.name().unwrap_or_else(|_| "unknown-input".to_string());
            let default_sample_rate = dev.default_input_config().ok().map(|c| c.sample_rate().0);
            devices.push(AudioDeviceInfo {
                name,
                is_input: true,
                is_output: false,
                default_sample_rate,
            });
        }
    }

    if let Ok(outputs) = host.output_devices() {
        for dev in outputs {
            let name = dev.name().unwrap_or_else(|_| "unknown-output".to_string());
            let default_sample_rate = dev.default_output_config().ok().map(|c| c.sample_rate().0);
            devices.push(AudioDeviceInfo {
                name,
                is_input: false,
                is_output: true,
                default_sample_rate,
            });
        }
    }

    devices
}

/// Hardware `cpal` audio backend adapter (gracefully degrades on headless machines).
pub struct CpalAudioBackend {
    sample_rate: u32,
}

impl CpalAudioBackend {
    pub fn new(sample_rate: u32) -> Self {
        Self { sample_rate }
    }
}

impl Default for CpalAudioBackend {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl AudioBackend for CpalAudioBackend {
    fn name(&self) -> &'static str {
        "cpal"
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn is_virtual(&self) -> bool {
        false
    }

    fn list_devices(&self) -> Result<Vec<AudioDeviceInfo>, IoError> {
        Ok(list_audio_devices())
    }

    fn process_duplex(&mut self, _tx: &[f32], _rx: &mut [f32]) -> Result<usize, IoError> {
        let host = cpal::default_host();
        if host.default_input_device().is_none() || host.default_output_device().is_none() {
            return Err(IoError::DeviceUnavailable(
                "no full-duplex cpal input/output devices available".to_string(),
            ));
        }
        Err(IoError::DeviceUnavailable(
            "callback streaming must be driven via open cpal stream or VirtualBackendAdapter"
                .to_string(),
        ))
    }
}

/// Adapter exposing `openschroeder_virtual_rig::AcousticPlant` as an [`AudioBackend`].
pub struct VirtualBackendAdapter {
    plant: AcousticPlant,
    tx_scratch: Vec<f64>,
    rx_scratch: Vec<f64>,
}

impl VirtualBackendAdapter {
    pub fn new(config: PlantConfig) -> Self {
        Self {
            plant: AcousticPlant::new(config),
            tx_scratch: vec![0.0; 4096],
            rx_scratch: vec![0.0; 4096],
        }
    }

    pub fn plant(&self) -> &AcousticPlant {
        &self.plant
    }

    pub fn plant_mut(&mut self) -> &mut AcousticPlant {
        &mut self.plant
    }
}

impl AudioBackend for VirtualBackendAdapter {
    fn name(&self) -> &'static str {
        "virtual-rig"
    }

    fn sample_rate(&self) -> u32 {
        self.plant.sample_rate()
    }

    fn is_virtual(&self) -> bool {
        true
    }

    fn list_devices(&self) -> Result<Vec<AudioDeviceInfo>, IoError> {
        let sr = Some(self.plant.sample_rate());
        Ok(vec![
            AudioDeviceInfo {
                name: "VirtualDAC_Speakers".to_string(),
                is_input: false,
                is_output: true,
                default_sample_rate: sr,
            },
            AudioDeviceInfo {
                name: "VirtualADC_Mic".to_string(),
                is_input: true,
                is_output: false,
                default_sample_rate: sr,
            },
        ])
    }

    fn process_duplex(&mut self, tx: &[f32], rx: &mut [f32]) -> Result<usize, IoError> {
        let total = tx.len().min(rx.len());
        let mut offset = 0;
        while offset < total {
            let chunk = (total - offset).min(self.tx_scratch.len());
            for i in 0..chunk {
                self.tx_scratch[i] = tx[offset + i] as f64;
            }
            let processed = self
                .plant
                .process_block(&self.tx_scratch[..chunk], &mut self.rx_scratch[..chunk]);
            for i in 0..processed {
                rx[offset + i] = self.rx_scratch[i] as f32;
            }
            offset += processed;
        }
        Ok(total)
    }
}

/// Real-time safe callback helper: zero allocations, locks, I/O, or logging.
///
/// Sanitizes `NaN`/`Inf`, applies hard rail clamping, tracks block peak, and flags clipping.
#[inline]
pub fn rt_sanitize_clamp_and_meter(
    input: &[f32],
    output: &mut [f32],
    rail: f32,
    peak_out: &mut f32,
    clipped_out: &mut bool,
) -> usize {
    let n = input.len().min(output.len());
    let limit = if rail.is_finite() && rail > 0.0 {
        rail
    } else {
        1.0
    };
    let mut peak = 0.0_f32;
    let mut clipped = false;

    for i in 0..n {
        let raw = input[i];
        let val = if raw.is_nan() {
            clipped = true;
            0.0
        } else if raw > limit {
            clipped = true;
            limit
        } else if raw < -limit {
            clipped = true;
            -limit
        } else {
            raw
        };
        output[i] = val;
        let abs_v = val.abs();
        if abs_v > peak {
            peak = abs_v;
        }
    }

    *peak_out = peak;
    *clipped_out = clipped;
    n
}

/// Zero-allocation howling safety interlock counter (must trip `< 30 ms`).
///
/// Returns `true` when sustained high-level energy exceeds `threshold` for at least `trip_samples`.
#[inline]
pub fn rt_howling_interlock_step(
    samples: &[f32],
    threshold_rms: f32,
    sustained_samples: &mut usize,
    trip_samples: usize,
) -> bool {
    if samples.is_empty() {
        return *sustained_samples >= trip_samples;
    }
    let mut sum_sq = 0.0_f32;
    for &s in samples {
        let v = if s.is_finite() { s } else { 1.0 };
        sum_sq += v * v;
    }
    let rms = (sum_sq / samples.len() as f32).sqrt();
    if rms >= threshold_rms {
        *sustained_samples = sustained_samples.saturating_add(samples.len());
    } else {
        *sustained_samples = 0;
    }
    *sustained_samples >= trip_samples
}
