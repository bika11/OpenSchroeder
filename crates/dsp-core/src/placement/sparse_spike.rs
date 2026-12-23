//! FISTA L1 sparse spike deconvolution ("Acoustic X-Ray") with adaptive gradient restart
//! (O'Donoghue & Candès 2015).

use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

use crate::types::DspError;

fn forward_conv_direct(x: &[f64], w: &[f64], out: &mut [f64]) {
    let n = x.len();
    let m = w.len();
    out.fill(0.0);
    for (i, &xi) in x.iter().enumerate() {
        if xi == 0.0 {
            continue;
        }
        let max_j = m.min(n - i);
        for j in 0..max_j {
            out[i + j] += xi * w[j];
        }
    }
}

fn adjoint_conv_direct(y: &[f64], w: &[f64], out: &mut [f64]) {
    let n = y.len();
    let m = w.len();
    for i in 0..n {
        let max_j = m.min(n - i);
        let mut s = 0.0;
        for j in 0..max_j {
            s += y[i + j] * w[j];
        }
        out[i] = s;
    }
}

/// Solve `min_r 0.5 * ||w * r - h||_2^2 + lam * ||r||_1` via FISTA with adaptive restart.
pub fn sparse_spike_fista(
    ir: &[f64],
    wavelet: &[f64],
    lam: f64,
    n_iter: usize,
) -> Result<Vec<f64>, DspError> {
    if ir.is_empty() || wavelet.is_empty() {
        return Err(DspError::InvalidInput(
            "ir and wavelet must be non-empty".into(),
        ));
    }
    if lam < 0.0 || n_iter == 0 {
        return Err(DspError::InvalidInput(
            "lam must be non-negative and n_iter must be positive".into(),
        ));
    }

    let n = ir.len();
    let m = wavelet.len();
    let n_fft = (n + m).max(2048).next_power_of_two();

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let ifft = planner.plan_fft_inverse(n_fft);

    let mut w_spec = vec![Complex64::new(0.0, 0.0); n_fft];
    for (i, &val) in wavelet.iter().enumerate() {
        w_spec[i] = Complex64::new(val, 0.0);
    }
    fft.process(&mut w_spec);

    // Exact upper bound on ||A||_2^2 of causal convolution.
    let lipschitz = w_spec
        .iter()
        .map(|z| z.norm_sqr())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let step = 1.0 / lipschitz;
    let thresh = lam * step;

    let use_fft = n.saturating_mul(m) > 200_000;
    let w_conj: Vec<Complex64> = if use_fft {
        w_spec.iter().map(|z| z.conj()).collect()
    } else {
        Vec::new()
    };
    let mut fft_buf = if use_fft {
        vec![Complex64::new(0.0, 0.0); n_fft]
    } else {
        Vec::new()
    };
    let inv_nfft = 1.0 / n_fft as f64;

    let mut r = vec![0.0_f64; n];
    let mut r_new = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut resid = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; n];
    let mut t = 1.0_f64;

    for _ in 0..n_iter {
        if use_fft {
            // Forward convolution via FFT
            fft_buf.fill(Complex64::new(0.0, 0.0));
            for i in 0..n {
                fft_buf[i].re = z[i];
            }
            fft.process(&mut fft_buf);
            for i in 0..n_fft {
                fft_buf[i] *= w_spec[i];
            }
            ifft.process(&mut fft_buf);
            for i in 0..n {
                resid[i] = fft_buf[i].re * inv_nfft - ir[i];
            }
            // Adjoint correlation via FFT
            fft_buf.fill(Complex64::new(0.0, 0.0));
            for i in 0..n {
                fft_buf[i].re = resid[i];
            }
            fft.process(&mut fft_buf);
            for i in 0..n_fft {
                fft_buf[i] *= w_conj[i];
            }
            ifft.process(&mut fft_buf);
            for i in 0..n {
                grad[i] = fft_buf[i].re * inv_nfft;
            }
        } else {
            forward_conv_direct(&z, wavelet, &mut resid);
            for i in 0..n {
                resid[i] -= ir[i];
            }
            adjoint_conv_direct(&resid, wavelet, &mut grad);
        }

        // Proximal step (soft threshold) + restart criterion dot(z - r_new, r_new - r) > 0.
        let mut restart_dot = 0.0;
        for i in 0..n {
            let v = z[i] - step * grad[i];
            let rn = if v > thresh {
                v - thresh
            } else if v < -thresh {
                v + thresh
            } else {
                0.0
            };
            let diff = rn - r[i];
            restart_dot += (z[i] - rn) * diff;
            r_new[i] = rn;
        }

        if restart_dot > 0.0 {
            t = 1.0;
            z.copy_from_slice(&r_new);
        } else {
            let t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
            let beta = (t - 1.0) / t_new;
            for i in 0..n {
                z[i] = r_new[i] + beta * (r_new[i] - r[i]);
            }
            t = t_new;
        }
        r.copy_from_slice(&r_new);
    }

    Ok(r)
}
