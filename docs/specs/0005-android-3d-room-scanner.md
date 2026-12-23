# Spec 0005: Android 3D Room Scanner & Inverse Chirp Speaker Pinning

- **Status:** Draft
- **Date:** 2026-12-23
- **Related ADR(s):** [ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md), [ADR-0004](../adr/0004-project-identity-license-and-ecosystem.md)

## 1. Goal & Scope

Enable a standard **ARCore-capable Android phone (no iPhone LiDAR required)** to build a **watertight 3D acoustic room mesh**, seed indoor wall material absorption priors $\alpha(f)$, and auto-pin L/R speaker 3D coordinates inside **45–60 seconds** — bridged cleanly into Tauri v2 + pure-Rust `dsp-core`. Out of scope: photorealistic 3D Gaussian Splatting (optional viewer only, never used for acoustic simulation).

## 2. Mathematical / Algorithmic Specification

### 2.1 ARCore Capture & On-Device Indoor Material Priors
- Configure `Config.DepthMode.RAW_DEPTH_ONLY` (unfiltered metric depth `acquireRawDepthImage16Bits()` in mm + `acquireRawDepthConfidenceImage()` gated at **`conf >= 160`**, range **`0.4–5.0 m`**) + `Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL`.
- **Budget phone fallback (Tier 2):** If `RAW_DEPTH_ONLY` is unsupported, fall back cleanly to Plane Detection + Magicplan-style **Corner-Tap** floorplan mode.
- **Indoor Material Labeling (do NOT use ARCore Scene Semantics — outdoor-only):** Run INT8 **DeepLabV3+ MobileNetV3** or **SegFormer-B0** (ADE20K/ScanNet) via LiteRT/MediaPipe at `256×256`–`512×512`, **`1–2 Hz` on keyframes only**; multi-view majority-vote onto faces using an 11-class absorption taxonomy (`drywall, glass, curtain, carpet, hardwood, sofa, bookshelf, open_archway...`) as initial priors for Spec 0002 calibration.
- **Drift Mitigation:** Prompt loop-closing perimeter walk; attach pins to ARCore `Anchor`s; cross-check scanned $(L, W, H)$ against axial room modes $f_1 = c/(2L)$.

### 2.2 Pure-Rust 4-Stage Watertight Polygon Closure (`dsp-core::room_mesh`)
1. **Sparse `5 cm` voxel TSDF/surfel accumulation** (require `≥ 3` multi-view hits to reject DfM floaters).
2. **Gravity-aligned dominant frame:** Floor/ceiling from horizontal planes + `y` histogram; dominant Manhattan (`90°`) axes with Atlanta-world fallback (`45°` walls); sequential RANSAC seeded by vertical planes.
3. **2.5D cell-complex closure (clean-room, zero GPL):** Project wall segments to 2D $(x, z)$, form planar line arrangement, label Interior vs. Exterior via camera free-space ray voting + min-cut, union Interior cells (`clipper2` / `i_triangle`) → guaranteed simple watertight polygon extruded `[y_floor, y_ceil]`.
4. **Dual-Solver Export:**
   - **ISM:** Material sub-patches + interior obstacles (`> 0.5 m`) as OBBs in **`parry3d` BVH**.
   - **2.5D FEM:** **`spade`** constrained Delaunay (`Δx ≈ 15 cm`), sparse `(K, M)` (`faer`/`sprs`) with Robin boundary impedance → lowest 60–100 eigenmodes.

### 2.3 Inverse Acoustic Chirp Trilateration (Joint L+R Clock Coupling)
- Emit time-slotted `1.5–12 kHz` LFM/ESS chirps (`40 ms`, every `250 ms`) from L and R while user walks a 5 s diverse 3D arc ($K \ge 6$ poses, gate phone speed **`≤ 0.25 m/s`**).
- Matched filter + **first-path rising-edge** detection (`6σ` above noise floor) rejects wall reflections.
- Pseudorange model accounting for camera-to-mic offset $\mathbf{o}_{\text{mic}}$ and shared DAC clock offset $b_L = b_R = b = c\tau_0$:
  $$r_k = \|\mathbf{p}_k^{\text{mic}} - \mathbf{s}_j\|_2 + b + \epsilon_k, \qquad \mathbf{p}_k^{\text{mic}} = \mathbf{p}_k^{\text{cam}} + \mathbf{R}_k\mathbf{o}_{\text{mic}}$$
- Solve jointly for $(\mathbf{s}_L, \mathbf{s}_R, b)$ via **Huber-IRLS Levenberg–Marquardt** (`nalgebra`). Use AR tap-to-pin on floor plane for subwoofers (refined by `60–140 Hz` phase alignment).

### 2.4 Tauri v2 + ARCore Bridge (`plugins/tauri-plugin-room-scanner/`)
- **Punch-hole layout:** Insert ARCore `GLSurfaceView` behind transparent `WebView` during scan (60 fps native passthrough).
- **Zero-copy JNI:** Throttle keyframes (`> 12 cm` or `> 10°`, max `2–4 Hz`); read `ByteBuffer` directly in Rust via `get_direct_buffer_address`.
- **Rust → WebView:** Binary geometry/heatmap deltas via `tauri::ipc::Channel` (`ArrayBuffer` → `Float32Array`).
- **Shared 3D Renderer:** **Three.js (WebGL2)** for Dollhouse, Modal Scrubber GLSL shaders, Reflection Targets, and **AR Ghost Speaker Footprints**.

## 3. Numerical Precision & Real-Time Budget

- Mesh reconstruction, RANSAC, cell closure, and LM trilateration in **`f64`** off audio/UI threads.
- Keep AR keyframe push CPU/battery low (`2–4 Hz` depth, `1–2 Hz` segmentation); native GL overlay locked at camera frame rate.

## 4. Safety & Validity Guardrails

- Explicit Android `CAMERA` & `RECORD_AUDIO` runtime permission flow; all scanning and segmentation stay 100% on-device.
- Guard against invalid depth (`0` mm), low confidence (`< 160`), and non-manifold/self-intersecting polygons before invoking FEM.

## 5. Golden Fixture & Verification Plan

- Synthetic ARCore keyframe & noisy depth fixtures in `tests/fixtures/room_scanner/`:
  - Closed 2D floorplan area matches ground truth (rect, L-shape, 45° bay window) within **`±3%`** and passes strict watertight manifold check.
  - Joint L+R chirp trilateration with synthetic `+180 ms` clock offset and 2 multipath outlier frames recovers speaker 3D coordinates within **`≤ 3.0 cm` RMSE**.
  - On-device benchmark verifies thermal stability across a continuous `60 s` scan without frame drops or memory leaks.
