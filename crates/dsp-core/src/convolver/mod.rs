//! Real-time safe zero-allocation biquad cascade & overlap-add FFT convolver.
//!
//! Guarantees zero heap allocations, zero locks, and NaN/Inf/denormal safety inside
//! audio processing callbacks after construction.

use crate::types::{DspError, SosCoeffs};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex64;
use std::sync::Arc;

const DENORMAL_FLUSH: f64 = 1e-30;

#[inline]
fn sanitize(x: f64) -> f64 {
    if !x.is_finite() || x.abs() < DENORMAL_FLUSH {
        0.0
    } else {
        x
    }
}

/// Zero-allocation, zero-lock Direct Form II Transposed biquad cascade in `f64`.
#[derive(Debug, Clone)]
pub struct BiquadCascadeF64 {
    coeffs: Vec<SosCoeffs>,
    s1: Vec<f64>,
    s2: Vec<f64>,
}

impl BiquadCascadeF64 {
    pub fn new(coeffs: Vec<SosCoeffs>) -> Result<Self, DspError> {
        for c in &coeffs {
            if !(c.b0.is_finite()
                && c.b1.is_finite()
                && c.b2.is_finite()
                && c.a1.is_finite()
                && c.a2.is_finite())
            {
                return Err(DspError::InvalidInput(
                    "biquad coefficients must be finite".into(),
                ));
            }
        }
        let n = coeffs.len();
        Ok(Self {
            coeffs,
            s1: vec![0.0; n],
            s2: vec![0.0; n],
        })
    }

    /// Clear all filter delay states.
    pub fn reset(&mut self) {
        self.s1.fill(0.0);
        self.s2.fill(0.0);
    }

    /// Process a single sample with zero allocations, NaN/Inf recovery, and denormal flushing.
    #[inline]
    pub fn process_sample(&mut self, input: f64) -> f64 {
        let mut x = sanitize(input);
        for i in 0..self.coeffs.len() {
            let c = &self.coeffs[i];
            let s1 = self.s1[i];
            let s2 = self.s2[i];
            let y = c.b0 * x + s1;
            if !y.is_finite() {
                self.s1[i] = 0.0;
                self.s2[i] = 0.0;
                x = 0.0;
                continue;
            }
            let next_s1 = c.b1 * x - c.a1 * y + s2;
            let next_s2 = c.b2 * x - c.a2 * y;
            self.s1[i] = sanitize(next_s1);
            self.s2[i] = sanitize(next_s2);
            x = sanitize(y);
        }
        x
    }

    /// Process a buffer in-place with zero allocations.
    pub fn process_block(&mut self, buf: &mut [f64]) {
        for sample in buf.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }
}

/// Pre-allocated FFT overlap-add convolver using `realfft`.
///
/// After [`OverlapAddConvolver::new`], [`OverlapAddConvolver::process_block`] performs
/// **zero heap allocations** and is block-size invariant across arbitrary chunk sizes.
pub struct OverlapAddConvolver {
    block_size: usize,
    fft_size: usize,
    ir_len: usize,
    inv_fft_size: f64,
    fft_fwd: Arc<dyn RealToComplex<f64>>,
    fft_inv: Arc<dyn ComplexToReal<f64>>,
    ir_spec: Vec<Complex64>,
    in_buf: Vec<f64>,
    fft_time: Vec<f64>,
    fft_spec: Vec<Complex64>,
    fwd_scratch: Vec<Complex64>,
    inv_scratch: Vec<Complex64>,
    overlap: Vec<f64>,
    out_fifo: Vec<f64>,
    in_pos: usize,
    out_read_pos: usize,
    out_avail: usize,
}

impl OverlapAddConvolver {
    /// Construct an overlap-add convolver for impulse response `ir` and internal FFT hop `block_size`.
    pub fn new(ir: &[f64], block_size: usize) -> Result<Self, DspError> {
        if ir.is_empty() {
            return Err(DspError::InvalidInput("ir must be non-empty".into()));
        }
        if block_size == 0 {
            return Err(DspError::InvalidInput("block_size must be >= 1".into()));
        }
        if ir.iter().any(|v| !v.is_finite()) {
            return Err(DspError::InvalidInput("ir contains non-finite values".into()));
        }

        let ir_len = ir.len();
        let min_fft = block_size + ir_len - 1;
        let fft_size = min_fft.next_power_of_two().max(2);

        let mut planner = RealFftPlanner::<f64>::new();
        let fft_fwd = planner.plan_fft_forward(fft_size);
        let fft_inv = planner.plan_fft_inverse(fft_size);

        let mut ir_time = vec![0.0; fft_size];
        ir_time[..ir_len].copy_from_slice(ir);
        let mut ir_spec = fft_fwd.make_output_vec();
        fft_fwd
            .process(&mut ir_time, &mut ir_spec)
            .map_err(|e| DspError::SolverFailed(format!("ir fft failed: {e}")))?;

        let spec_len = ir_spec.len();
        let fwd_scratch = fft_fwd.make_scratch_vec();
        let inv_scratch = fft_inv.make_scratch_vec();
        Ok(Self {
            block_size,
            fft_size,
            ir_len,
            inv_fft_size: 1.0 / fft_size as f64,
            fft_fwd,
            fft_inv,
            ir_spec,
            in_buf: vec![0.0; block_size],
            fft_time: vec![0.0; fft_size],
            fft_spec: vec![Complex64::new(0.0, 0.0); spec_len],
            fwd_scratch,
            inv_scratch,
            overlap: vec![0.0; fft_size],
            out_fifo: vec![0.0; block_size],
            in_pos: 0,
            out_read_pos: 0,
            out_avail: 0,
        })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn ir_len(&self) -> usize {
        self.ir_len
    }

    /// Clear all internal audio buffers and overlap tails (zero allocations).
    pub fn reset(&mut self) {
        self.in_buf.fill(0.0);
        self.fft_time.fill(0.0);
        self.overlap.fill(0.0);
        self.out_fifo.fill(0.0);
        self.in_pos = 0;
        self.out_read_pos = 0;
        self.out_avail = 0;
    }

    /// Convolve one full `block_size` chunk from `self.in_buf` into `self.out_fifo`.
    /// Zero allocations.
    #[inline]
    fn process_hop(&mut self) {
        let bs = self.block_size;
        self.fft_time[..bs].copy_from_slice(&self.in_buf[..bs]);
        self.fft_time[bs..].fill(0.0);

        let _ = self.fft_fwd.process_with_scratch(&mut self.fft_time, &mut self.fft_spec, &mut self.fwd_scratch);
        for (x, &h) in self.fft_spec.iter_mut().zip(self.ir_spec.iter()) {
            *x *= h;
        }
        let _ = self.fft_inv.process_with_scratch(&mut self.fft_spec, &mut self.fft_time, &mut self.inv_scratch);

        let scale = self.inv_fft_size;
        let tail_len = (bs + self.ir_len - 1).min(self.fft_size);
        for i in 0..bs {
            let y = sanitize(self.fft_time[i] * scale + self.overlap[i]);
            self.out_fifo[i] = y;
        }
        let rem = tail_len.saturating_sub(bs);
        for i in 0..rem {
            self.overlap[i] = sanitize(self.fft_time[bs + i] * scale + self.overlap[bs + i]);
        }
        if rem < self.fft_size {
            self.overlap[rem..].fill(0.0);
        }
        self.in_pos = 0;
        self.out_read_pos = 0;
        self.out_avail = bs;
    }

    /// Process an arbitrary-length input block into `output` (same length as `input`).
    ///
    /// Performs **zero heap allocations** after `new()`. Latency is fixed at `block_size`
    /// samples regardless of the caller's slice length (block-size invariant).
    pub fn process_block(&mut self, input: &[f64], output: &mut [f64]) {
        debug_assert_eq!(input.len(), output.len());
        let n = input.len().min(output.len());
        for i in 0..n {
            // Drain ready sample if available, else emit 0 during initial latency fill
            output[i] = if self.out_avail > 0 {
                let y = self.out_fifo[self.out_read_pos];
                self.out_read_pos += 1;
                self.out_avail -= 1;
                y
            } else {
                0.0
            };

            self.in_buf[self.in_pos] = sanitize(input[i]);
            self.in_pos += 1;
            if self.in_pos == self.block_size {
                self.process_hop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc::rbj_biquad_coeffs;
    use crate::types::BiquadKind;

    #[test]
    fn biquad_cascade_zero_nan_fuzz_and_denormal_safe() {
        let c1 = rbj_biquad_coeffs(BiquadKind::Peaking, 120.0, 6.0, 4.0, 48000.0).unwrap();
        let c2 = rbj_biquad_coeffs(BiquadKind::LowShelf, 80.0, -4.0, 0.707, 48000.0).unwrap();
        let mut cascade = BiquadCascadeF64::new(vec![c1, c2]).unwrap();

        let mut buf = vec![0.0, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e-320, -0.5];
        buf.extend((0..200).map(|i| if i == 0 { 0.5 } else { 0.0 }));
        cascade.process_block(&mut buf);

        assert!(buf.iter().all(|v| v.is_finite()));
        assert!(cascade.process_sample(0.0).is_finite());
    }

    #[test]
    fn overlap_add_matches_direct_convolution_and_is_block_size_invariant() {
        let ir = vec![0.5, -0.25, 0.125, 0.75, -0.1, 0.05, 0.02];
        let mut x: Vec<f64> = (0..512)
            .map(|i| (0.13 * i as f64).sin() * 0.5 + if i == 10 { 1.0 } else { 0.0 })
            .collect();
        // Append trailing zeros to flush full latency
        x.resize(512 + 128, 0.0);

        // Reference direct convolution
        let mut direct = vec![0.0; x.len() + ir.len() - 1];
        for (i, &xi) in x.iter().enumerate() {
            for (j, &hj) in ir.iter().enumerate() {
                direct[i + j] += xi * hj;
            }
        }

        let hop = 64usize;
        let mut conv_ref = OverlapAddConvolver::new(&ir, hop).unwrap();
        let mut y_ref = vec![0.0; x.len()];
        conv_ref.process_block(&x, &mut y_ref);

        // Verify match to direct convolution shifted by fixed `hop` latency
        for i in hop..x.len() {
            let err = (y_ref[i] - direct[i - hop]).abs();
            assert!(err < 1e-11, "sample {i} mismatch: err={err}");
        }

        // Verify block-size invariance across 1, 17, 64, 128, 300
        for &chunk_len in &[1usize, 17, 64, 128, 300] {
            let mut conv = OverlapAddConvolver::new(&ir, hop).unwrap();
            let mut y = vec![0.0; x.len()];
            let mut pos = 0;
            while pos < x.len() {
                let end = (pos + chunk_len).min(x.len());
                conv.process_block(&x[pos..end], &mut y[pos..end]);
                pos = end;
            }
            for i in 0..x.len() {
                assert!(
                    (y[i] - y_ref[i]).abs() < 1e-14,
                    "chunk_len={chunk_len} sample={i} diverged"
                );
            }
        }
    }

    #[test]
    fn overlap_add_nan_fuzz_safe() {
        let ir = vec![0.25, 0.5, 0.25];
        let mut conv = OverlapAddConvolver::new(&ir, 32).unwrap();
        let x = vec![f64::NAN, 1.0, f64::INFINITY, -1.0, 1e-320, f64::NEG_INFINITY];
        let mut x_padded = x;
        x_padded.resize(128, 0.0);
        let mut y = vec![0.0; 128];
        conv.process_block(&x_padded, &mut y);
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
