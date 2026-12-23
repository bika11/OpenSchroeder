//! Clean-room physical acoustic treatment calculators plus OpenSCAD and
//! watertight manifold ASCII STL exporters.

use std::f64::consts::PI;
use std::fmt::Write;

use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::types::DspError;

/// Full surface impedance, reflection coefficient, and normal-incidence absorption output.
#[derive(Debug, Clone, PartialEq)]
pub struct MikiResult {
    pub z_s: Vec<Complex64>,
    pub reflection: Vec<Complex64>,
    pub alpha: Vec<f64>,
}

/// Miki (1990) porous absorber + rigid-backed air-gap 2×2 transfer-matrix method (TMM).
///
/// Uses the `e^{+j*w*t}` time convention and returns `(Z_s, R, alpha)` for normal incidence.
pub fn miki_surface_impedance(
    freqs: &[f64],
    thickness_m: f64,
    flow_resistivity: f64,
    air_gap_m: f64,
    rho0: f64,
    c: f64,
) -> Result<MikiResult, DspError> {
    if freqs.iter().any(|&f| f <= 0.0) {
        return Err(DspError::InvalidInput(
            "freqs must be strictly positive for Miki (1990)".into(),
        ));
    }
    if thickness_m < 0.0 || air_gap_m < 0.0 || flow_resistivity <= 0.0 || rho0 <= 0.0 || c <= 0.0 {
        return Err(DspError::InvalidInput(
            "thickness_m, air_gap_m >= 0 and flow_resistivity, rho0, c > 0 required".into(),
        ));
    }

    let z0 = rho0 * c;
    let i_unit = Complex64::new(0.0, 1.0);
    let mut z_s_vec = Vec::with_capacity(freqs.len());
    let mut r_vec = Vec::with_capacity(freqs.len());
    let mut a_vec = Vec::with_capacity(freqs.len());

    for &f in freqs {
        let k0 = 2.0 * PI * f / c;
        let x = 1000.0 * f / flow_resistivity;

        // Miki (1990) Eqs. (7)-(8) converted to SI flow resistivity (Pa*s/m^2).
        let z_c = Complex64::new(
            1.0 + 5.50 * x.powf(-0.632),
            -8.43 * x.powf(-0.632),
        ) * z0;
        let k_c = Complex64::new(
            1.0 + 7.81 * x.powf(-0.618),
            -11.41 * x.powf(-0.618),
        ) * k0;

        let kd_p = k_c * thickness_m;
        let c_p = kd_p.cos();
        let s_p = kd_p.sin();
        let t11 = c_p;
        let t12 = i_unit * z_c * s_p;
        let t21 = (i_unit / z_c) * s_p;
        let t22 = c_p;

        let (tot11, tot21) = if air_gap_m > 0.0 {
            let kd_a = k0 * air_gap_m;
            let c_a = kd_a.cos();
            let s_a = kd_a.sin();
            let a11 = Complex64::new(c_a, 0.0);
            let a21 = Complex64::new(0.0, s_a / z0);
            (t11 * a11 + t12 * a21, t21 * a11 + t22 * a21)
        } else {
            (t11, t21)
        };

        let z_s = tot11 / tot21;
        let refl = (z_s - z0) / (z_s + z0);
        let alpha = (1.0 - refl.norm_sqr()).clamp(0.0, 1.0);
        z_s_vec.push(z_s);
        r_vec.push(refl);
        a_vec.push(alpha);
    }

    Ok(MikiResult {
        z_s: z_s_vec,
        reflection: r_vec,
        alpha: a_vec,
    })
}

/// Normal-incidence absorption coefficient `alpha(f)` via Miki (1990) + 2×2 TMM.
pub fn miki_porous_absorber(
    freqs: &[f64],
    thickness_m: f64,
    flow_resistivity: f64,
    air_gap_m: f64,
) -> Result<Vec<f64>, DspError> {
    Ok(miki_surface_impedance(freqs, thickness_m, flow_resistivity, air_gap_m, 1.21, 343.0)?.alpha)
}

/// Helmholtz slat resonator tuning frequency (Hz) with Ingard/Rschevkin periodic slit end correction.
pub fn helmholtz_slat_freq(
    slot_w_m: f64,
    slat_b_m: f64,
    panel_t_m: f64,
    cavity_d_m: f64,
    c: f64,
) -> Result<f64, DspError> {
    if slot_w_m <= 0.0 || slat_b_m < 0.0 || panel_t_m <= 0.0 || cavity_d_m <= 0.0 || c <= 0.0 {
        return Err(DspError::InvalidInput(
            "geometric dimensions and c must be positive (slat_b_m >= 0)".into(),
        ));
    }
    let pitch = slot_w_m + slat_b_m;
    let open_ratio = slot_w_m / pitch;
    if open_ratio >= 1.0 {
        return Err(DspError::InvalidInput(
            "slot_w_m must be smaller than pitch (slat_b_m > 0)".into(),
        ));
    }
    let end_corr = -(2.0 * slot_w_m / PI) * (0.5 * PI * open_ratio).sin().ln();
    let t_eff = panel_t_m + end_corr;
    Ok((c / (2.0 * PI)) * (open_ratio / (cavity_d_m * t_eff)).sqrt())
}

/// Flanged circular-port Helmholtz resonator tuning frequency (Hz) with `1.7 * r` end correction.
pub fn helmholtz_port_freq(
    port_radius_m: f64,
    neck_length_m: f64,
    volume_m3: f64,
    c: f64,
) -> Result<f64, DspError> {
    if port_radius_m <= 0.0 || neck_length_m <= 0.0 || volume_m3 <= 0.0 || c <= 0.0 {
        return Err(DspError::InvalidInput(
            "port_radius_m, neck_length_m, volume_m3, and c must be strictly positive".into(),
        ));
    }
    let area = PI * port_radius_m * port_radius_m;
    let l_eff = neck_length_m + 1.7 * port_radius_m;
    Ok((c / (2.0 * PI)) * (area / (volume_m3 * l_eff)).sqrt())
}

/// Limp-mass membrane / diaphragmatic absorber resonant frequency (`~60 / sqrt(m * d)`).
pub fn membrane_trap_freq(mass_kg_m2: f64, cavity_d_m: f64) -> Result<f64, DspError> {
    if mass_kg_m2 <= 0.0 || cavity_d_m <= 0.0 {
        return Err(DspError::InvalidInput(
            "mass_kg_m2 and cavity_d_m must be strictly positive".into(),
        ));
    }
    Ok(60.0 / (mass_kg_m2 * cavity_d_m).sqrt())
}

/// Schroeder Quadratic Residue Diffuser (QRD) geometry and effective bandwidth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QrdDiffuserSpec {
    pub prime_n: usize,
    pub f_design_hz: f64,
    pub sequence: Vec<usize>,
    pub well_depths_m: Vec<f64>,
    pub max_depth_m: f64,
    pub well_width_m: f64,
    pub total_width_m: f64,
    pub f_low_hz: f64,
    pub f_high_hz: f64,
    pub f_plate_hz: f64,
}

fn is_odd_prime(n: usize) -> bool {
    if n < 3 || n % 2 == 0 {
        return false;
    }
    let mut d = 3;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// Compute Schroeder QRD sequence, well depths, width, and operating bandwidth.
pub fn qrd_diffuser(prime_n: usize, f_design: f64, c: f64) -> Result<QrdDiffuserSpec, DspError> {
    if !is_odd_prime(prime_n) {
        return Err(DspError::InvalidInput(format!(
            "prime_n must be an odd prime >= 3, got {prime_n}"
        )));
    }
    if f_design <= 0.0 || c <= 0.0 {
        return Err(DspError::InvalidInput(
            "f_design and c must be strictly positive".into(),
        ));
    }

    let sequence: Vec<usize> = (0..prime_n).map(|n| (n * n) % prime_n).collect();
    let unit_depth = c / (2.0 * prime_n as f64 * f_design);
    let well_depths_m: Vec<f64> = sequence.iter().map(|&s| s as f64 * unit_depth).collect();
    let max_depth_m = well_depths_m.iter().copied().fold(0.0_f64, f64::max);
    let f_plate_hz = prime_n as f64 * f_design;
    let well_width_m = c / (2.0 * f_plate_hz);
    Ok(QrdDiffuserSpec {
        prime_n,
        f_design_hz: f_design,
        sequence,
        well_depths_m,
        max_depth_m,
        well_width_m,
        total_width_m: prime_n as f64 * well_width_m,
        f_low_hz: 0.5 * f_design,
        f_high_hz: f_plate_hz,
        f_plate_hz,
    })
}

/// Generate a parametric OpenSCAD script for 3D printing or CNC routing a Schroeder QRD.
pub fn qrd_to_openscad(qrd: &QrdDiffuserSpec) -> String {
    let fin_mm = (qrd.well_width_m * 1000.0 * 0.12).clamp(2.0, 6.0);
    let backing_mm = 6.0_f64;
    let panel_h_mm = (qrd.total_width_m * 1000.0).max(200.0);
    let well_w_mm = qrd.well_width_m * 1000.0;
    let max_d_mm = qrd.max_depth_m * 1000.0;
    let total_w_mm = qrd.prime_n as f64 * well_w_mm + (qrd.prime_n + 1) as f64 * fin_mm;

    let mut s = String::new();
    let _ = writeln!(s, "// OpenSchroeder Parametric QRD Diffuser (N={}, f_design={:.1} Hz)", qrd.prime_n, qrd.f_design_hz);
    let _ = writeln!(s, "// Bandwidth: {:.0} Hz - {:.0} Hz | Total width: {:.1} mm | Max well depth: {:.1} mm", qrd.f_low_hz, qrd.f_high_hz, total_w_mm, max_d_mm);
    let _ = writeln!(s, "// License: MIT OR Apache-2.0\n");
    let _ = writeln!(s, "prime_n = {};", qrd.prime_n);
    let _ = writeln!(s, "well_width = {well_w_mm:.3};");
    let _ = writeln!(s, "fin_thickness = {fin_mm:.3};");
    let _ = writeln!(s, "backing_thickness = {backing_mm:.3};");
    let _ = writeln!(s, "panel_height = {panel_h_mm:.3};");
    let _ = writeln!(s, "max_depth = {max_d_mm:.3};");
    let depths_str: Vec<String> = qrd
        .well_depths_m
        .iter()
        .map(|d| format!("{:.3}", d * 1000.0))
        .collect();
    let _ = writeln!(s, "well_depths = [{}];\n", depths_str.join(", "));
    let _ = writeln!(s, "total_width = prime_n * well_width + (prime_n + 1) * fin_thickness;");
    let _ = writeln!(s, "union() {{");
    let _ = writeln!(s, "    // Solid backing plate");
    let _ = writeln!(s, "    cube([total_width, panel_height, backing_thickness]);");
    let _ = writeln!(s, "    // Outer and inter-well divider fins");
    let _ = writeln!(s, "    for (i = [0 : prime_n]) {{");
    let _ = writeln!(s, "        translate([i * (well_width + fin_thickness), 0, backing_thickness])");
    let _ = writeln!(s, "            cube([fin_thickness, panel_height, max_depth]);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    // Stepped well riser blocks (height = max_depth - well_depth)");
    let _ = writeln!(s, "    for (i = [0 : prime_n - 1]) {{");
    let _ = writeln!(s, "        riser_h = max_depth - well_depths[i];");
    let _ = writeln!(s, "        if (riser_h > 0.01) {{");
    let _ = writeln!(s, "            translate([fin_thickness + i * (well_width + fin_thickness), 0, backing_thickness])");
    let _ = writeln!(s, "                cube([well_width, panel_height, riser_h]);");
    let _ = writeln!(s, "        }}");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    s
}

#[inline]
fn write_facet(out: &mut String, n: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) {
    let _ = writeln!(out, "  facet normal {:.6e} {:.6e} {:.6e}", n[0], n[1], n[2]);
    let _ = writeln!(out, "    outer loop");
    let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", a[0], a[1], a[2]);
    let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", b[0], b[1], b[2]);
    let _ = writeln!(out, "      vertex {:.6} {:.6} {:.6}", c[0], c[1], c[2]);
    let _ = writeln!(out, "    endloop");
    let _ = writeln!(out, "  endfacet");
}

#[inline]
fn write_quad(out: &mut String, n: [f64; 3], v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) {
    write_facet(out, n, v0, v1, v2);
    write_facet(out, n, v0, v2, v3);
}

/// Export a Schroeder QRD diffuser as a **strictly watertight, 2-manifold ASCII STL** (units: mm).
///
/// Built from a conforming rectilinear `(X, Z)` cell decomposition extruded along `Y`
/// so every boundary vertex and directed edge is shared identically with zero T-junctions
/// or duplicate coplanar faces.
pub fn qrd_to_ascii_stl(qrd: &QrdDiffuserSpec) -> String {
    let fin_mm = (qrd.well_width_m * 1000.0 * 0.12).clamp(2.0, 6.0);
    let backing_mm = 6.0_f64;
    let panel_h_mm = (qrd.total_width_m * 1000.0).max(200.0);
    let well_w_mm = qrd.well_width_m * 1000.0;
    let max_d_mm = qrd.max_depth_m * 1000.0;
    let top_z_mm = backing_mm + max_d_mm;

    // Build monotone X slabs: [fin, well_0, fin, well_1, ..., well_{N-1}, fin].
    let mut xs = Vec::with_capacity(2 * qrd.prime_n + 2);
    let mut slab_z = Vec::with_capacity(2 * qrd.prime_n + 1);
    let mut x_cur = 0.0_f64;
    xs.push(x_cur);
    for i in 0..qrd.prime_n {
        // Left/inter-well fin
        x_cur += fin_mm;
        xs.push(x_cur);
        slab_z.push(top_z_mm);

        // Well floor height
        let riser = (max_d_mm - qrd.well_depths_m[i] * 1000.0).max(0.0);
        let z_well = backing_mm + riser;
        x_cur += well_w_mm;
        xs.push(x_cur);
        slab_z.push(z_well);
    }
    // Closing fin
    x_cur += fin_mm;
    xs.push(x_cur);
    slab_z.push(top_z_mm);

    // Collect sorted, deduplicated Z breakpoints (tolerance 1e-4 mm) to eliminate T-junctions.
    let mut zs_raw: Vec<f64> = vec![0.0, top_z_mm];
    for &z in &slab_z {
        zs_raw.push(z);
    }
    zs_raw.sort_by(|a, b| a.total_cmp(b));
    let mut zs: Vec<f64> = Vec::with_capacity(zs_raw.len());
    for z in zs_raw {
        if zs.last().is_none_or(|&prev| (z - prev).abs() > 1e-4) {
            zs.push(z);
        }
    }

    let nx = slab_z.len();
    let nz = zs.len() - 1;
    // Cell (ix, iz) is occupied iff its top edge zs[iz + 1] <= slab_z[ix] + tol.
    let mut occupied = vec![vec![false; nz]; nx];
    for ix in 0..nx {
        for iz in 0..nz {
            occupied[ix][iz] = zs[iz + 1] <= slab_z[ix] + 1e-4;
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "solid openschroeder_qrd_n{}", qrd.prime_n);

    for ix in 0..nx {
        let x0 = xs[ix];
        let x1 = xs[ix + 1];
        for iz in 0..nz {
            if !occupied[ix][iz] {
                continue;
            }
            let z0 = zs[iz];
            let z1 = zs[iz + 1];

            // Front face (-Y, outward normal [0, -1, 0])
            write_quad(
                &mut out,
                [0.0, -1.0, 0.0],
                [x0, 0.0, z0],
                [x1, 0.0, z0],
                [x1, 0.0, z1],
                [x0, 0.0, z1],
            );
            // Back face (+Y, outward normal [0, +1, 0])
            write_quad(
                &mut out,
                [0.0, 1.0, 0.0],
                [x1, panel_h_mm, z0],
                [x0, panel_h_mm, z0],
                [x0, panel_h_mm, z1],
                [x1, panel_h_mm, z1],
            );

            // Bottom face (-Z) if exposed
            if iz == 0 || !occupied[ix][iz - 1] {
                write_quad(
                    &mut out,
                    [0.0, 0.0, -1.0],
                    [x0, panel_h_mm, z0],
                    [x1, panel_h_mm, z0],
                    [x1, 0.0, z0],
                    [x0, 0.0, z0],
                );
            }
            // Top face (+Z) if exposed
            if iz + 1 == nz || !occupied[ix][iz + 1] {
                write_quad(
                    &mut out,
                    [0.0, 0.0, 1.0],
                    [x0, 0.0, z1],
                    [x1, 0.0, z1],
                    [x1, panel_h_mm, z1],
                    [x0, panel_h_mm, z1],
                );
            }
            // Left face (-X) if exposed
            if ix == 0 || !occupied[ix - 1][iz] {
                write_quad(
                    &mut out,
                    [-1.0, 0.0, 0.0],
                    [x0, panel_h_mm, z0],
                    [x0, 0.0, z0],
                    [x0, 0.0, z1],
                    [x0, panel_h_mm, z1],
                );
            }
            // Right face (+X) if exposed
            if ix + 1 == nx || !occupied[ix + 1][iz] {
                write_quad(
                    &mut out,
                    [1.0, 0.0, 0.0],
                    [x1, 0.0, z0],
                    [x1, panel_h_mm, z0],
                    [x1, panel_h_mm, z1],
                    [x1, 0.0, z1],
                );
            }
        }
    }

    let _ = writeln!(out, "endsolid openschroeder_qrd_n{}", qrd.prime_n);
    out
}

/// Subwavelength coiled-space quarter-wave acoustic metamaterial bass tile specification
/// (Li & Assouar 2016).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoiledMetamaterialSpec {
    pub target_hz: f64,
    pub wavelength_m: f64,
    pub effective_length_m: f64,
    pub target_surface_resistance_rayl: f64,
    pub target_imag_impedance_rayl: f64,
    pub n_channels: usize,
    pub channel_width_m: f64,
    pub channel_height_m: f64,
    pub outer_thickness_m: f64,
    pub outer_width_m: f64,
    pub critical_coupling_hint: String,
}

/// Quarter-wave effective coiled length, folded serpentine geometry, and critical-coupling
/// target impedance (Li & Assouar 2016).
pub fn coiled_metamaterial_plan(
    target_hz: f64,
    c: f64,
    rho0: f64,
) -> Result<CoiledMetamaterialSpec, DspError> {
    if target_hz <= 0.0 || c <= 0.0 || rho0 <= 0.0 {
        return Err(DspError::InvalidInput(
            "target_hz, c, and rho0 must be strictly positive".into(),
        ));
    }
    let wavelength_m = c / target_hz;
    let effective_length_m = 0.25 * wavelength_m;
    let z0 = rho0 * c;

    // Fold the quarter-wave channel into a slim subwavelength serpentine cavity.
    let wall_t = 0.004_f64;
    let channel_height_m = 0.025_f64;
    let n_channels = ((effective_length_m / 0.14).ceil() as usize).clamp(4, 16);
    let channel_len_each = effective_length_m / n_channels as f64;
    let channel_width_m = (channel_len_each * 0.90).clamp(0.05, 0.22);
    let outer_thickness_m = n_channels as f64 * (channel_height_m + wall_t) + wall_t;
    let outer_width_m = channel_width_m + 2.0 * wall_t + 0.02;

    let critical_coupling_hint = format!(
        "Tune perforated neck/slit damping so surface impedance hits critical coupling Re(Z_s) = {z0:.1} Pa*s/m (rho0*c0) and Im(Z_s) = 0 at {target_hz:.1} Hz."
    );

    Ok(CoiledMetamaterialSpec {
        target_hz,
        wavelength_m,
        effective_length_m,
        target_surface_resistance_rayl: z0,
        target_imag_impedance_rayl: 0.0,
        n_channels,
        channel_width_m,
        channel_height_m,
        outer_thickness_m,
        outer_width_m,
        critical_coupling_hint,
    })
}

/// Generate a parametric OpenSCAD script for a coiled-space metamaterial bass tile.
pub fn coiled_metamaterial_openscad(plan: &CoiledMetamaterialSpec) -> String {
    let wall_mm = 4.0_f64;
    let ch_h_mm = plan.channel_height_m * 1000.0;
    let ch_w_mm = plan.channel_width_m * 1000.0;
    let tile_depth_mm = 120.0_f64;
    let total_t_mm = plan.outer_thickness_m * 1000.0;
    let total_w_mm = plan.outer_width_m * 1000.0;
    let slit_gap_mm = (ch_w_mm * 0.18).clamp(12.0, 30.0);

    let mut s = String::new();
    let _ = writeln!(s, "// OpenSchroeder Coiled-Space Metamaterial Bass Tile (f0={:.1} Hz)", plan.target_hz);
    let _ = writeln!(s, "// Effective quarter-wave length: {:.3} m | Target Re(Z_s): {:.1} Rayl", plan.effective_length_m, plan.target_surface_resistance_rayl);
    let _ = writeln!(s, "// License: MIT OR Apache-2.0\n");
    let _ = writeln!(s, "n_channels = {};", plan.n_channels);
    let _ = writeln!(s, "wall_t = {wall_mm:.2};");
    let _ = writeln!(s, "ch_height = {ch_h_mm:.2};");
    let _ = writeln!(s, "ch_width = {ch_w_mm:.2};");
    let _ = writeln!(s, "slit_gap = {slit_gap_mm:.2};");
    let _ = writeln!(s, "tile_depth = {tile_depth_mm:.2};");
    let _ = writeln!(s, "outer_w = {total_w_mm:.2};");
    let _ = writeln!(s, "outer_h = {total_t_mm:.2};\n");
    let _ = writeln!(s, "difference() {{");
    let _ = writeln!(s, "    cube([outer_w, tile_depth, outer_h]);");
    let _ = writeln!(s, "    // Folded serpentine quarter-wave channels");
    let _ = writeln!(s, "    for (k = [0 : n_channels - 1]) {{");
    let _ = writeln!(s, "        z0 = wall_t + k * (ch_height + wall_t);");
    let _ = writeln!(s, "        translate([wall_t, wall_t, z0])");
    let _ = writeln!(s, "            cube([outer_w - 2 * wall_t, tile_depth - 2 * wall_t, ch_height]);");
    let _ = writeln!(s, "        // Alternating baffle turn-around openings");
    let _ = writeln!(s, "        if (k < n_channels - 1) {{");
    let _ = writeln!(s, "            x_turn = (k % 2 == 0) ? (outer_w - wall_t - slit_gap) : wall_t;");
    let _ = writeln!(s, "            translate([x_turn, wall_t, z0 + ch_height - 0.1])");
    let _ = writeln!(s, "                cube([slit_gap, tile_depth - 2 * wall_t, wall_t + 0.2]);");
    let _ = writeln!(s, "        }}");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    // Front critical-coupling entrance slit");
    let _ = writeln!(s, "    translate([wall_t, -0.1, wall_t])");
    let _ = writeln!(s, "        cube([slit_gap, wall_t + 0.2, ch_height]);");
    let _ = writeln!(s, "}}");
    s
}
