# Android 3D Room Scanner & Acoustic Digital Twin (No iPhone LiDAR Required)

> Date: 2026-12-23 · Companion spec: [Spec 0005](../specs/0005-android-3d-room-scanner.md) · Stack: Tauri v2 + ARCore + Pure-Rust `dsp-core` ([ADR-0002](../adr/0002-tech-stack-and-scope-focus.md), [ADR-0004](../adr/0004-project-identity-license-and-ecosystem.md)).

---

## 1. Google ARCore Capabilities on Standard Android Phones

- **Depth API (`RAW_DEPTH_ONLY` — NOT `AUTOMATIC`):**
  - Synthesizes metric depth from **Depth-from-Motion (DfM)** on standard single-camera Android phones (transparently fusing hardware ToF/stereo when available).
  - `Config.DepthMode.RAW_DEPTH_ONLY` returns unfiltered metric depth via `frame.acquireRawDepthImage16Bits()` (16-bit mm, `0` = invalid) plus per-pixel confidence via `frame.acquireRawDepthConfidenceImage()` (`0–255`; gate at **`conf >= 160`**).
  - Back-project via `frame.getCamera().getImageIntrinsics()` $(f_x, f_y, c_x, c_y)$ into 3D world space using `camera.getPose()`.
  - **Envelope:** `160×120` (typical DfM) up to `640×480` (ToF); optimal accuracy **`0.5–5.0 m`** (ideal for domestic rooms). DfM fails if spinning in place (zero parallax) or on glass, mirrors, dark glossy TVs, and blank white walls.
- **CRITICAL CATCH — ARCore Scene Semantics API is Outdoor-Only (`Observed`):**
  - Google's `SemanticLabel` enum only contains outdoor classes (`SKY, BUILDING, TREE, ROAD, SIDEWALK, TERRAIN, STRUCTURE, OBJECT, VEHICLE, PERSON, WATER, UNLABELED`) — **no indoor walls, windows, doors, carpets, or sofas.**
  - **On-Device Replacement:** Run a lightweight INT8-quantized indoor segmentation model (**DeepLabV3+ MobileNetV3** or **SegFormer-B0** trained on **ADE20K / ScanNet**) via **LiteRT (TFLite) / MediaPipe `ImageSegmenter`** (GPU/NNAPI, CPU fallback) at **`256×256`–`512×512` @ 1–2 Hz** on keyframes only (prevents thermal throttling). Back-project labels by multi-view majority vote onto reconstructed faces to seed octave-band absorption priors $\alpha(125\text{–}4000\text{ Hz})$ (using an 11-class material taxonomy inspired by Meta's `AcousticRooms` dataset), which acoustic calibration (Spec 0002) then refines against measured `RT60` and ETC peaks.
- **Planes & VIO Drift Mitigation:**
  - Enable `Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL` (tracking `getPolygon()` and `getSubsumedBy()`).
  - Typical 1–2 min walk drift: **~1–3 cm/m**. Mitigate via (1) **loop-closing perimeter walk** (start/end at same corner), (2) persistent **ARCore `Anchor`s** for user pins, and (3) **acoustic scale check** comparing scanned $(L, W, H)$ against axial room modes $f_1 = c/(2L)$ and chirp ToF.

---

## 2. Reference Repositories & License Audit

| Repo | License | Role |
| :--- | :--- | :--- |
| `google-ar/arcore-android-sdk` & `codelab-raw-depth-api` | Apache-2.0 | Direct ARCore SDK + `RAW_DEPTH_ONLY` reference |
| `introlab/rtabmap` | BSD-3 | Android ARCore NDK SLAM + loop-closure reference |
| `isl-org/Open3D` | MIT | `ScalableTSDFVolume` prototyping in `dsp-ref/` |
| `neu-3dvi/PlanarRecon` / `ywyue/RoomFormer` | Apache-2.0 / MIT | Piecewise-planar / polygon reconstruction references |
| `facebookresearch/AcousticRooms` / `sound-spaces` | MIT / Research | Indoor material absorption taxonomy (332 materials / 11 classes) |
| `ArthurBrussee/brush` (3DGS) | Apache-2.0 | Optional photorealistic viewer **only** — *not* usable for ISM/FEM (unstructured splats lack watertight boundaries) |
| `LiangliangNan/PolyFit` / `ManhattanModeler` | **GPL-3.0** | Clean-room math only ([ADR-0003](../adr/0003-rea-clean-room-teardown-policy.md)) |
| `math-fem` (`math_audio_fem`) | **GPL-3.0+** | **Do NOT depend on** — write clean-room 2.5D FEM in `dsp-core` |

---

## 3. Pure-Rust 4-Stage Watertight Acoustic Mesh Pipeline

Acoustics does **not** want a 150k-triangle Marching Cubes mesh: ISM wants **6–30 clean planar faces** + coarse obstacle OBBs, and 2.5D Helmholtz FEM wants a **watertight manifold polygon** meshed at $\Delta x \approx 15\text{–}17\text{ cm}$.

1. **Confidence-Gated Sparse Voxel Accumulation (`5 cm`):** Hashed TSDF/surfel map (`conf >= 160`, `0.4–5.0 m`, require `≥ 3` multi-view hits to reject DfM floaters).
2. **Gravity-Aligned Dominant Frame + Hybrid Planes:** Lock floor/ceiling from ARCore horizontal planes + `y` histogram; lock dominant **Manhattan (90°)** axes with **Atlanta-world** fallback for 45° bay windows; run sequential RANSAC seeded by ARCore vertical planes.
3. **2.5D Watertight Floorplan Closure:** Project walls to 2D $(x, z)$, form planar line arrangement (cell complex), label **Interior vs. Exterior** via camera free-space ray voting + min-cut, union Interior cells (`clipper2` / `i_triangle`) → guaranteed simple watertight polygon (L-shapes, alcoves, angled walls). Extrude `[y_floor, y_ceil]` into manifold B-rep mesh.
4. **Dual-Solver Export:**
   - **ISM:** Attach semantic patches (windows, open archways $\alpha \approx 0.9$, rugs) + cluster interior obstacles `> 0.5 m` (sofa, coffee table) into OBBs inside a **`parry3d` BVH**.
   - **FEM:** Triangulate 2D floor polygon with **`spade`** ($\Delta x \approx 15\text{ cm}$ Steiner refinement), assemble sparse $(K, M)$ with Robin boundary impedance (`faer`/`sprs`), extract lowest 60–100 eigenmodes.

---

## 4. Automatic Speaker & Seat Pinning (No Tape Measure)

Invert classic localization: ARCore supplies known 6DoF phone poses $\mathbf{p}_k$ while speakers emit time-slotted `1.5–12 kHz` LFM/ESS chirps (40 ms, every `250 ms` — safe inside phone mic flat band, ~`2.7 cm` resolution).

- **Pseudorange Model (handles async DAC/phone clock offset $b_j = c\tau_0$):**
  $$r_k = \|\mathbf{p}_k^{\text{mic}} - \mathbf{s}_j\|_2 + b_j + \epsilon_k, \qquad \mathbf{p}_k^{\text{mic}} = \mathbf{p}_k^{\text{cam}} + \mathbf{R}_k \mathbf{o}_{\text{mic}}$$
- **First-path rising edge** (`6σ` above noise floor) rejects wall reflections; gate out frames with phone speed `> 0.25 m/s` (Doppler).
- **Joint L+R Clock Coupling:** Because L and R share one DAC clock ($b_L = b_R = b$), solving $(\mathbf{s}_L, \mathbf{s}_R, b)$ jointly via **Huber-IRLS Levenberg–Marquardt** (`nalgebra`) locks relative L–R separation to **`±2–3 cm`**.
- **Subwoofer & Seat:** AR tap-to-pin on floor plane for subs (wavelengths too long for crisp ToF), refined by `60–140 Hz` phase alignment; "Pin My Seat" captures ear-height pose + look vector.

---

## 5. Tauri v2 + ARCore Bridge Architecture

Dedicated plugin `plugins/tauri-plugin-room-scanner/`:
- **Punch-Hole Camera Layering:** Insert ARCore `GLSurfaceView` at index `0` behind Tauri's `WebView`; set WebView background transparent only while scanning (60 fps native AR passthrough, zero camera frames through JS).
- **Zero-Copy JNI Bridge (`2–4 Hz` keyframes, `> 12 cm` or `> 10°` move):** Pass `depthImage.planes[0].buffer` / `confImage.planes[0].buffer` directly via `env.get_direct_buffer_address(...)` into Rust.
- **Rust → WebView Streaming:** Compact binary geometry/heatmap deltas over `tauri::ipc::Channel` as raw `ArrayBuffer` → `Float32Array`.
- **Shared 3D Renderer:** **Three.js (WebGL2)** inside WebView for the interactive 3D Dollhouse, Placement Coach, and Modal Scrubber — 100% shared across Linux/Windows/Android/PWA!

---

## 6. 45–60s Walk-Around UX & Live Acoustic Overlays

1. **Preflight & Tier Check (5 s):** Tier 1 (`RAW_DEPTH_ONLY` full scan) or Tier 2 (**Corner-Tap** floorplan fallback for budget phones without Depth API).
2. **Guided Perimeter Walk (25–35 s):** Translucent live wall ribbons + top-down 2D mini-map closing at start corner + parallax coaching (*"Glide sideways slowly — don't spin in place"*).
3. **Fail-Safe Corner Tap & Dollhouse Review (10 s):** Patch glass/blank-wall gaps with one tap, tag `Large Window` / `Open Archway` / `Thick Rug`, review draggable L×W×H Dollhouse + Schroeder $f_S$.
4. **Auto-Pin Speakers & Seat (15 s):** 5-second chirp arc snaps L/R/Sub into the dollhouse.

**Signature Live AR & Dollhouse Overlays:**
- **First-Reflection Mirror Targets ("Acoustic X-Ray")** color-coded by ITU-R BS.1116 severity.
- **Interactive Bass Modal Scrubber** (`20–250 Hz` translucent ear-height FEM pressure slice in exact irregular room).
- **AR Ghost Speaker Footprints** showing exact PI-BO recommended moves right on the real floor (post-move chirp verifies `±3 cm`).
