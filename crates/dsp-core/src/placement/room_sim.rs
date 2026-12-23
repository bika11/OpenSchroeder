//! Dual-band shoebox room simulator (damped eigenmodes, exact 6-wall SBIR,
//! Schroeder frequency, leaky cabin pressure zone, and Allen & Berkley 1979 3D ISM).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::traits::RoomModel;
use crate::types::{DspError, RoomGeometry, SpeakerPose, Vec3};

/// Canonical wall names ordered as `[x0, x1, y0, y1, z0, z1]`
/// (left, right, front, rear, floor, ceiling).
pub const WALL_NAMES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];

/// Acoustic eigenmode classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModeKind {
    Dc,
    Axial,
    Tangential,
    Oblique,
}

impl ModeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModeKind::Dc => "dc",
            ModeKind::Axial => "axial",
            ModeKind::Tangential => "tangential",
            ModeKind::Oblique => "oblique",
        }
    }
}

/// Single shoebox acoustic eigenmode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Eigenmode {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub freq_hz: f64,
    pub kind: ModeKind,
}

/// Single-boundary Speaker Boundary Interference Response (SBIR) cancellation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SbirNotch {
    pub wall: String,
    pub direct_dist_m: f64,
    pub reflection_dist_m: f64,
    pub path_diff_m: f64,
    pub delay_ms: f64,
    pub f_null_hz: f64,
    pub mirror_point: Vec3,
}

/// Single specular Image Source Method arrival.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reflection {
    pub order: usize,
    pub delay_s: f64,
    pub delay_ms: f64,
    pub distance_m: f64,
    pub amplitude: f64,
    pub level_db_rel: f64,
    pub image_pos: Vec3,
    pub wall_hits: [usize; 6],
    pub mirror_point: Option<Vec3>,
    pub wall: Option<String>,
}

/// Output of the 3D specular Image Source Method.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsmResult {
    pub ir: Vec<f64>,
    pub fs: u32,
    pub direct_delay_s: f64,
    pub itdg_ms: f64,
    pub reflections: Vec<Reflection>,
    pub first_reflections: BTreeMap<String, Reflection>,
}

#[inline]
fn vec3_get(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

#[inline]
fn vec3_set(v: &mut Vec3, axis: usize, val: f64) {
    match axis {
        0 => v.x = val,
        1 => v.y = val,
        _ => v.z = val,
    }
}

#[inline]
fn line_plane_hit(p1: Vec3, p2: Vec3, axis: usize, plane_val: f64) -> Vec3 {
    let denom = vec3_get(p2, axis) - vec3_get(p1, axis);
    let mut hit = if denom.abs() < 1e-15 {
        Vec3::new(
            0.5 * (p1.x + p2.x),
            0.5 * (p1.y + p2.y),
            0.5 * (p1.z + p2.z),
        )
    } else {
        let t = (plane_val - vec3_get(p1, axis)) / denom;
        Vec3::new(
            p1.x + t * (p2.x - p1.x),
            p1.y + t * (p2.y - p1.y),
            p1.z + t * (p2.z - p1.z),
        )
    };
    vec3_set(&mut hit, axis, plane_val);
    hit
}

#[inline]
fn axis_bounces(m: i32, p: i32) -> (usize, usize) {
    if p == 0 {
        let b = m.unsigned_abs() as usize;
        (b, b)
    } else if m > 0 {
        ((m - 1) as usize, m as usize)
    } else {
        ((1 - m) as usize, (-m) as usize)
    }
}

fn add_fractional_impulse(ir: &mut [f64], delay_samples: f64, amplitude: f64, half_width: isize) {
    let n = ir.len() as isize;
    let center = delay_samples.floor() as isize;
    let i0 = (center - half_width).max(0);
    let i1 = (center + half_width + 2).min(n);
    if i0 >= i1 {
        return;
    }
    let hw_plus_1 = (half_width + 1) as f64;
    for i in i0..i1 {
        let x = i as f64 - delay_samples;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            let px = PI * x;
            px.sin() / px
        };
        let u = (x / hw_plus_1).clamp(-1.0, 1.0);
        let win = 0.5 * (1.0 + (PI * u).cos());
        ir[i as usize] += amplitude * sinc * win;
    }
}

impl RoomGeometry {
    /// Validate physical room dimensions, sound speed, and wall absorptions.
    pub fn validate(&self) -> Result<(), DspError> {
        if self.lx <= 0.0 || self.ly <= 0.0 || self.lz <= 0.0 {
            return Err(DspError::InvalidInput(
                "room dimensions (lx, ly, lz) must be strictly positive".into(),
            ));
        }
        if self.speed_of_sound <= 0.0 {
            return Err(DspError::InvalidInput(
                "speed_of_sound must be strictly positive".into(),
            ));
        }
        for &a in &self.alphas {
            if !(0.0..1.0).contains(&a) {
                return Err(DspError::InvalidInput(
                    "wall absorption coefficients must lie in [0.0, 1.0)".into(),
                ));
            }
        }
        Ok(())
    }

    /// Area-weighted mean Sabine absorption coefficient.
    pub fn mean_alpha(&self) -> f64 {
        let a_yz = self.ly * self.lz;
        let a_xz = self.lx * self.lz;
        let a_xy = self.lx * self.ly;
        let areas = [a_yz, a_yz, a_xz, a_xz, a_xy, a_xy];
        let dot: f64 = areas.iter().zip(self.alphas.iter()).map(|(a, b)| a * b).sum();
        dot / self.surface_area_m2()
    }

    /// Lowest axial room mode frequency `c / (2 * max_dim)`.
    pub fn f1_hz(&self) -> f64 {
        self.speed_of_sound / (2.0 * self.max_dim())
    }

    /// Sabine RT60 estimate in seconds.
    pub fn sabine_rt60(&self) -> f64 {
        let alpha_bar = self.mean_alpha().max(1e-6);
        0.1611 * self.volume_m3() / (self.surface_area_m2() * alpha_bar)
    }

    /// Schroeder crossover frequency `f_S = 2000 * sqrt(RT60 / V)` in Hz.
    pub fn schroeder_freq(&self, rt60: f64) -> Result<f64, DspError> {
        self.validate()?;
        if rt60 <= 0.0 {
            return Err(DspError::InvalidInput("rt60 must be strictly positive".into()));
        }
        Ok(2000.0 * (rt60 / self.volume_m3()).sqrt())
    }

    /// Enumerate rigid-wall shoebox eigenmodes up to `f_max` Hz sorted by frequency.
    pub fn eigenmodes(&self, f_max: f64, include_dc: bool) -> Vec<Eigenmode> {
        if f_max <= 0.0 || self.lx <= 0.0 || self.ly <= 0.0 || self.lz <= 0.0 || self.speed_of_sound <= 0.0 {
            return Vec::new();
        }
        let nx_max = (2.0 * f_max * self.lx / self.speed_of_sound).floor() as usize;
        let ny_max = (2.0 * f_max * self.ly / self.speed_of_sound).floor() as usize;
        let nz_max = (2.0 * f_max * self.lz / self.speed_of_sound).floor() as usize;
        let mut modes = Vec::new();
        for nx in 0..=nx_max {
            let kx = nx as f64 / self.lx;
            for ny in 0..=ny_max {
                let ky = ny as f64 / self.ly;
                for nz in 0..=nz_max {
                    if !include_dc && nx == 0 && ny == 0 && nz == 0 {
                        continue;
                    }
                    let kz = nz as f64 / self.lz;
                    let f_n = 0.5 * self.speed_of_sound * (kx * kx + ky * ky + kz * kz).sqrt();
                    if f_n > f_max {
                        continue;
                    }
                    let nonzero = (nx > 0) as u8 + (ny > 0) as u8 + (nz > 0) as u8;
                    let kind = match nonzero {
                        0 => ModeKind::Dc,
                        1 => ModeKind::Axial,
                        2 => ModeKind::Tangential,
                        _ => ModeKind::Oblique,
                    };
                    modes.push(Eigenmode {
                        nx,
                        ny,
                        nz,
                        freq_hz: f_n,
                        kind,
                    });
                }
            }
        }
        modes.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        modes
    }

    /// Damped eigenmode transfer function (constant volume-acceleration monopole).
    ///
    /// Uses:
    /// `H(w) = (c^2 / V) * sum_n [ eps_n * psi_n(src) * psi_n(mic) / (w_n^2 - w^2 + 2j * delta_n * w) ]`
    ///
    /// When `damping` is `Some(zeta)`, uses constant modal damping `delta_n = zeta * w_n`.
    /// When `damping` is `None`, computes per-mode decay constants from the 6 wall absorptions
    /// via Kuttruff's modal perturbation formula.
    pub fn modal_response(
        &self,
        src: Vec3,
        mic: Vec3,
        freqs: &[f64],
        damping: Option<f64>,
        f_max: f64,
    ) -> Result<Vec<Complex64>, DspError> {
        self.validate()?;
        if let Some(zeta) = damping {
            if zeta < 0.0 {
                return Err(DspError::InvalidInput("damping must be non-negative".into()));
            }
        }
        if freqs.is_empty() {
            return Ok(Vec::new());
        }
        let f_grid_max = freqs.iter().copied().fold(0.0_f64, f64::max);
        let cutoff = f_max.max(f_grid_max.min(f_max + 150.0));
        let modes = self.eigenmodes(cutoff, false);

        let scale = self.speed_of_sound * self.speed_of_sound / self.volume_m3();
        let ax = self.alphas[0] + self.alphas[1];
        let ay = self.alphas[2] + self.alphas[3];
        let az = self.alphas[4] + self.alphas[5];

        // Precompute per-mode numerator, wn^2, and 2*delta_n.
        let mut nums = Vec::with_capacity(modes.len());
        let mut wn2s = Vec::with_capacity(modes.len());
        let mut two_deltas = Vec::with_capacity(modes.len());
        for m in &modes {
            let ex = if m.nx == 0 { 1.0 } else { 2.0 };
            let ey = if m.ny == 0 { 1.0 } else { 2.0 };
            let ez = if m.nz == 0 { 1.0 } else { 2.0 };
            let eps = ex * ey * ez;
            let psi_s = (PI * m.nx as f64 * src.x / self.lx).cos()
                * (PI * m.ny as f64 * src.y / self.ly).cos()
                * (PI * m.nz as f64 * src.z / self.lz).cos();
            let psi_r = (PI * m.nx as f64 * mic.x / self.lx).cos()
                * (PI * m.ny as f64 * mic.y / self.ly).cos()
                * (PI * m.nz as f64 * mic.z / self.lz).cos();
            let wn = 2.0 * PI * m.freq_hz;
            let delta = match damping {
                Some(zeta) => zeta * wn,
                None => {
                    let d = (self.speed_of_sound / 16.0)
                        * (ex * ax / self.lx + ey * ay / self.ly + ez * az / self.lz);
                    d.max(1e-3 * wn)
                }
            };
            nums.push(scale * eps * psi_s * psi_r);
            wn2s.push(wn * wn);
            two_deltas.push(2.0 * delta);
        }

        let mut out = Vec::with_capacity(freqs.len());
        for &f in freqs {
            let w = 2.0 * PI * f;
            let w2 = w * w;
            let mut sum = Complex64::new(0.0, 0.0);
            for i in 0..nums.len() {
                let re = wn2s[i] - w2;
                let im = two_deltas[i] * w;
                let denom2 = re * re + im * im;
                if denom2 > 0.0 {
                    let fac = nums[i] / denom2;
                    sum.re += fac * re;
                    sum.im -= fac * im;
                }
            }
            out.push(sum);
        }
        Ok(out)
    }

    /// Damped eigenmode magnitude response in dB.
    pub fn modal_response_mag_db(
        &self,
        src: Vec3,
        mic: Vec3,
        freqs: &[f64],
        damping: Option<f64>,
        f_max: f64,
    ) -> Result<Vec<f64>, DspError> {
        let tf = self.modal_response(src, mic, freqs, damping, f_max)?;
        Ok(tf
            .into_iter()
            .map(|h| 20.0 * h.norm().max(1e-12).log10())
            .collect())
    }

    /// Exact 3D 6-boundary SBIR path differences, null frequencies, and mirror points.
    pub fn sbir_notches(&self, src: Vec3, mic: Vec3) -> Vec<SbirNotch> {
        let d0 = src.dist(&mic);
        let planes: [(&str, usize, f64); 6] = [
            ("x0", 0, 0.0),
            ("x1", 0, self.lx),
            ("y0", 1, 0.0),
            ("y1", 1, self.ly),
            ("z0", 2, 0.0),
            ("z1", 2, self.lz),
        ];
        let mut notches = Vec::with_capacity(6);
        for (wall, axis, val) in planes {
            let mut img = src;
            vec3_set(&mut img, axis, 2.0 * val - vec3_get(src, axis));
            let dw = mic.dist(&img);
            let delta_r = (dw - d0).max(0.0);
            let delay_ms = 1000.0 * delta_r / self.speed_of_sound;
            let f_null_hz = if delta_r > 1e-12 {
                self.speed_of_sound / (2.0 * delta_r)
            } else {
                f64::INFINITY
            };
            let mirror_point = line_plane_hit(img, mic, axis, val);
            notches.push(SbirNotch {
                wall: wall.to_string(),
                direct_dist_m: d0,
                reflection_dist_m: dw,
                path_diff_m: delta_r,
                delay_ms,
                f_null_hz,
                mirror_point,
            });
        }
        notches
    }

    /// Leaky pressure-zone cabin gain in dB (+12.04 dB/oct below `f1`, capped at `f_leak`).
    ///
    /// Uses `|H(f)|^2 = (f1^4 + f^4) / (f_leak^4 + f^4)`.
    pub fn cabin_pressure_zone(&self, freqs: &[f64], f_leak: f64) -> Result<Vec<f64>, DspError> {
        self.validate()?;
        if f_leak <= 0.0 {
            return Err(DspError::InvalidInput("f_leak must be strictly positive".into()));
        }
        if freqs.iter().any(|&f| f < 0.0) {
            return Err(DspError::InvalidInput("freqs must be non-negative".into()));
        }
        let f1 = self.f1_hz();
        let f1_4 = f1.powi(4);
        let fl_4 = f_leak.powi(4);
        Ok(freqs
            .iter()
            .map(|&f| {
                let f4 = f.powi(4);
                let mag_sq = (f1_4 + f4) / (fl_4 + f4);
                10.0 * mag_sq.max(1e-30).log10()
            })
            .collect())
    }

    /// Allen & Berkley (1979) 3D shoebox specular ISM with exact 1st-reflection mirrors.
    pub fn ism_early_reflections(
        &self,
        src: Vec3,
        mic: Vec3,
        max_order: usize,
        fs: u32,
        ir_len_s: f64,
    ) -> Result<IsmResult, DspError> {
        ism_early_reflections(self, src, mic, max_order, fs, ir_len_s)
    }
}

/// Allen & Berkley (1979) 3D shoebox specular ISM returning reflection list and synthetic IR.
pub fn ism_early_reflections(
    room: &RoomGeometry,
    src: Vec3,
    mic: Vec3,
    max_order: usize,
    fs: u32,
    ir_len_s: f64,
) -> Result<IsmResult, DspError> {
    room.validate()?;
    if fs == 0 || ir_len_s <= 0.0 {
        return Err(DspError::InvalidInput(
            "fs and ir_len_s must be strictly positive".into(),
        ));
    }

    let refl_coef: [f64; 6] = [
        (1.0 - room.alphas[0]).sqrt(),
        (1.0 - room.alphas[1]).sqrt(),
        (1.0 - room.alphas[2]).sqrt(),
        (1.0 - room.alphas[3]).sqrt(),
        (1.0 - room.alphas[4]).sqrt(),
        (1.0 - room.alphas[5]).sqrt(),
    ];
    let dims = [room.lx, room.ly, room.lz];
    let n_samples = (ir_len_s * fs as f64).round() as usize;
    let mut ir = vec![0.0_f64; n_samples];

    let d_direct = src.dist(&mic).max(1e-6);
    let amp_direct = 1.0 / (4.0 * PI * d_direct);
    let t_direct = d_direct / room.speed_of_sound;
    let mo = max_order as i32;

    let mut reflections = Vec::new();
    let mut first_reflections = BTreeMap::new();

    for mx in -mo..=mo {
        for px in 0..=1 {
            let (nx0, nx1) = axis_bounces(mx, px);
            let ox = nx0 + nx1;
            if ox > max_order {
                continue;
            }
            let ix = (1 - 2 * px) as f64 * src.x + 2.0 * mx as f64 * room.lx;

            for my in -mo..=mo {
                for py in 0..=1 {
                    let (ny0, ny1) = axis_bounces(my, py);
                    let oy = ny0 + ny1;
                    if ox + oy > max_order {
                        continue;
                    }
                    let iy = (1 - 2 * py) as f64 * src.y + 2.0 * my as f64 * room.ly;

                    for mz in -mo..=mo {
                        for pz in 0..=1 {
                            let (nz0, nz1) = axis_bounces(mz, pz);
                            let oz = nz0 + nz1;
                            let order = ox + oy + oz;
                            if order > max_order {
                                continue;
                            }
                            let iz = (1 - 2 * pz) as f64 * src.z + 2.0 * mz as f64 * room.lz;

                            let img = Vec3::new(ix, iy, iz);
                            let dist = mic.dist(&img).max(1e-6);
                            let delay_s = dist / room.speed_of_sound;
                            if delay_s >= ir_len_s {
                                continue;
                            }

                            let hits = [nx0, nx1, ny0, ny1, nz0, nz1];
                            let mut atten = 1.0;
                            for i in 0..6 {
                                if hits[i] > 0 {
                                    atten *= refl_coef[i].powi(hits[i] as i32);
                                }
                            }
                            let amp = atten / (4.0 * PI * dist);
                            let level_db_rel = 20.0 * (amp / amp_direct).max(1e-12).log10();

                            let mut mirror = None;
                            let mut wall_name = None;
                            if order == 1 {
                                let hit_idx = hits.iter().position(|&h| h == 1).unwrap();
                                let w = WALL_NAMES[hit_idx].to_string();
                                let axis = hit_idx / 2;
                                let plane_val = if hit_idx % 2 == 0 { 0.0 } else { dims[axis] };
                                mirror = Some(line_plane_hit(img, mic, axis, plane_val));
                                wall_name = Some(w);
                            }

                            let refl = Reflection {
                                order,
                                delay_s,
                                delay_ms: 1000.0 * (delay_s - t_direct),
                                distance_m: dist,
                                amplitude: amp,
                                level_db_rel,
                                image_pos: img,
                                wall_hits: hits,
                                mirror_point: mirror,
                                wall: wall_name.clone(),
                            };
                            if let Some(w) = wall_name {
                                first_reflections.insert(w, refl.clone());
                            }
                            reflections.push(refl);
                            add_fractional_impulse(&mut ir, delay_s * fs as f64, amp, 16);
                        }
                    }
                }
            }
        }
    }

    reflections.sort_by(|a, b| a.delay_s.total_cmp(&b.delay_s));
    let itdg_ms = reflections
        .iter()
        .filter(|r| r.order >= 1 && r.delay_ms > 0.0)
        .map(|r| r.delay_ms)
        .fold(f64::INFINITY, f64::min);

    Ok(IsmResult {
        ir,
        fs,
        direct_delay_s: t_direct,
        itdg_ms,
        reflections,
        first_reflections,
    })
}

/// Steady-state frequency response computed by summing exact ISM reflection phasors.
pub fn ism_transfer_response(
    room: &RoomGeometry,
    src: Vec3,
    mic: Vec3,
    freqs: &[f64],
    max_order: usize,
) -> Result<Vec<Complex64>, DspError> {
    let ism = ism_early_reflections(room, src, mic, max_order, 48_000, 0.5)?;
    let mut out = Vec::with_capacity(freqs.len());
    for &f in freqs {
        let w = 2.0 * PI * f;
        let mut sum = Complex64::new(0.0, 0.0);
        for refl in &ism.reflections {
            let phase = -w * refl.delay_s;
            sum.re += refl.amplitude * phase.cos();
            sum.im += refl.amplitude * phase.sin();
        }
        out.push(sum);
    }
    Ok(out)
}

/// Dual-band hybrid shoebox room simulator blending damped eigenmodes below the
/// Schroeder frequency with specular ISM above it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualBandRoomModel {
    pub f_max_modal_hz: f64,
    pub modal_damping: Option<f64>,
    pub ism_max_order: usize,
    pub f_leak_hz: f64,
}

impl Default for DualBandRoomModel {
    fn default() -> Self {
        Self {
            f_max_modal_hz: 350.0,
            modal_damping: Some(0.02),
            ism_max_order: 2,
            f_leak_hz: 18.0,
        }
    }
}

impl RoomModel for DualBandRoomModel {
    fn predict_mag_db(
        &self,
        room: &RoomGeometry,
        speaker: &SpeakerPose,
        mic: Vec3,
        freqs_hz: &[f64],
    ) -> Result<Vec<f64>, DspError> {
        room.validate()?;
        if freqs_hz.is_empty() {
            return Ok(Vec::new());
        }
        let rt60 = room.sabine_rt60().max(0.05);
        let f_s = room.schroeder_freq(rt60)?;
        let f_lo = 0.75 * f_s;
        let f_hi = 1.35 * f_s;

        let modal_idx: Vec<usize> = freqs_hz
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f < f_hi).then_some(i))
            .collect();
        let ism_idx: Vec<usize> = freqs_hz
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f > f_lo).then_some(i))
            .collect();

        let mut modal_db = vec![0.0; freqs_hz.len()];
        if !modal_idx.is_empty() {
            let f_sub: Vec<f64> = modal_idx.iter().map(|&i| freqs_hz[i]).collect();
            let cutoff = self.f_max_modal_hz.max(f_hi);
            let vals = room.modal_response_mag_db(
                speaker.position,
                mic,
                &f_sub,
                self.modal_damping,
                cutoff,
            )?;
            for (slot, val) in modal_idx.into_iter().zip(vals) {
                modal_db[slot] = val;
            }
        }

        let mut ism_db = vec![0.0; freqs_hz.len()];
        if !ism_idx.is_empty() {
            let f_sub: Vec<f64> = ism_idx.iter().map(|&i| freqs_hz[i]).collect();
            let tf = ism_transfer_response(room, speaker.position, mic, &f_sub, self.ism_max_order)?;
            for (slot, h) in ism_idx.into_iter().zip(tf) {
                ism_db[slot] = 20.0 * h.norm().max(1e-12).log10();
            }
        }

        let mut out = Vec::with_capacity(freqs_hz.len());
        for (i, &f) in freqs_hz.iter().enumerate() {
            let val = if f <= f_lo {
                modal_db[i]
            } else if f >= f_hi {
                ism_db[i]
            } else {
                let t = (f - f_lo) / (f_hi - f_lo);
                let w_ism = 0.5 * (1.0 - (PI * t).cos());
                (1.0 - w_ism) * modal_db[i] + w_ism * ism_db[i]
            };
            out.push(val);
        }
        Ok(out)
    }
}
