# Hardware Profile: Luxman L-3 Integrated Amplifier

> Living dossier for the user's primary vintage Hi-Fi target. Update the Servicing & Measurement Log below as restoration progresses.

---

## 1. Identity & Verified Specifications

- **Series / Era:** Luxman Studio Standard Series (SSS), **1978–1981** (alongside L-2, L-4, L-5).
- **Chassis Quirk:** Signal RCA jacks (Phono, Tuner, Aux, Tape 1/2) are in a **recessed panel on the bottom plate** (tilt amp to patch cables). Speaker terminals, AC outlets, and protector fuse caps are on the rear panel.
- **No `Pre-Out / Main-In` jumpers** — preamp and power amp are hardwired internally. Dual **Tape Monitor loops (`Tape 1` & `Tape 2`)** sit pre-volume-knob and support external DSP loops with instant physical A/B bypass.

| Parameter | Spec Target (Pass Criteria) |
| :--- | :--- |
| **Continuous Power Output** | 35W + 35W (JP) / **42W + 42W** (int'l/NA) into 8Ω, 20 Hz–20 kHz |
| **Power Stage Topology** | Direct-coupled pure-complementary **OCL** (main board **PB-1197**) |
| **Phono Stage** | 2-stage low-noise MM equalizer (**PB-1194 / PB-1195**) |
| **THD (at rated output)** | **< 0.04%–0.05%** |
| **IMD** | **< 0.08%** |
| **Frequency Response** | 15 Hz–60 kHz (-1 dB); power bandwidth 10 Hz–60 kHz (-3 dB) |
| **Damping Factor** | **≥ 65** (8Ω, 1 kHz) |
| **Phono (MM) Input** | 2.5 mV / 50 kΩ (S/N > 72–84 dB) |
| **Line Inputs (Tuner/Aux/Tape 1&2)** | 145 mV / 50 kΩ (S/N > 90–95 dB) |
| **Tone Controls** | Luxman NF-type independent **L & R Bass and Treble** (center-click true flat) |
| **Subsonic Filter** | **25 Hz (-6 dB/oct)** |
| **High-Cut Filter** | **7 kHz (-6 dB/oct)** |
| **Loudness Switch** | Low-level Fletcher-Munson bass/treble contour |
| **Protection** | Protector fuses (no heavy speaker-delay relay board on L-3) |

---

## 2. Known Failure Modes & Restoration Wisdom

1. **Aging Electrolytic Capacitors:**
   - Small-value electrolytics (1µF, 4.7µF, 10µF) on PB-1197 & preamp/tone boards dry out → thin bass, L/R asymmetry, channel dropouts. Typical replacements: Nichicon UPW/UHE/Muse, Panasonic FC/FR, or Elna Silmic II.
   - Main PSU filter cans (typically **6800µF**, often upgraded to **10,000µF**) rise in ESR → **100/120 Hz rectifier ripple hum** and rail sag.
   - Inspect mains board for aging paper-film **RIFA / X-Y suppression caps** (cracking/smoking hazard) → replace with modern X2 safety caps.
2. **Noisy Small-Signal Transistors ("Black Leg" Silver-Oxide Disease):**
   - Late-70s TO-92 2SA/2SC parts develop silver-oxide creep → static, popping, hiss, DC offset drift.
   - Notable L-3 parts: **2SA836 / 2SC1345** (front-end), **2SC2229** (bias/Vbe multiplier area, Q401/Q402 on PB-1197).
   - Common modern swaps: **KSC1845 / KSC2383** (NPN), **KSA992 / KSA1015** (PNP) — **CRITICAL: verify EBC vs. BCE pinout before soldering!**
3. **Output Transistor Caution:**
   - Original TO-3P complementary pair (**2SB686 / 2SD716**). Avoid substituting slower TO-220 parts (e.g., TIP41C/TIP42C), which can hurt stability or alter cold-start current. Always renew dried thermal compound on outputs and bias transistors.
4. **Oxidized Trimmers, Switches & Volume Pot:**
   - Open-frame **VR401 / VR402** trimmers oxidize → upgrade to **sealed multi-turn Bourns trimpots**.
   - **Tape Monitor** & **Input Selector** switches suffer intermittent dropouts until flushed with **DeoxIT D5**.
   - Dual-gang volume pot carbon track wear causes **low-volume L/R imbalance (7–9 o'clock arc)**.

---

## 3. Service Manual Alignment Reference (PB-1197)

> Official ~15-page service manual (`luxman_l-3_amplifier_sm.pdf`) is archived on Elektrotanya, HiFiEngine, AudioCircuit, and Hilberink. Always verify against your specific chassis/board revision and regional mains voltage!

1. **Always power up after internal work on a Dim Bulb Tester (DBT)** with **no speakers attached**.
2. **Warm-up:** ~1 minute idle before adjustments.
3. **DC Offset (`VR401a` L, `VR401b` R):** Measure DC at rear speaker terminals; adjust to **0 V** (±50 mV max).
4. **Idle Current / Bias (`VR402a` L, `VR402b` R):** Follow manual jumper-cut procedure on PB-1197 — bridge `(L)–(C)` with a **10Ω 1W resistor**, measure DC current across `(R)–(C)` (swap per manual for other channel), adjust to **50 mA**.

---

## 4. Mandatory Safety Rules for Bench Measurements

- **Dummy Load:** A 42W L-3 delivers ~18.3 Vrms (~26 Vpeak) into 8Ω. Use non-inductive **8Ω ≥ 100W** power resistors on heatsinks (burn hazard during continuous sweeps).
- **Soundcard Protection Box:** Never connect speaker outputs directly to an audio interface. Use a resistive **voltage divider (10:1 / 20:1)** with **DC-blocking caps** and **back-to-back diode/Zener clamps**.
- **Ground / Leakage Check:** Verify vintage 2-prong chassis-to-earth AC leakage with a DMM before connecting PC grounds; confirm negative speaker terminal ground reference (use differential/isolated input if unsure).
- **Zero-Risk Acoustic Alternative:** Start with **5-Minute Acoustic Triage** (mic near speaker + line-level test tones into Aux) — zero risk to soundcard or amplifier.

---

## 5. Servicing & Measurement Log

> Record serial number, PCB revision, baseline measurements, and post-repair deltas here.

- **Unit Serial #:** *(TBD)*
- **Mains Voltage / Region:** *(TBD)*
- **Speakers Paired:** *(TBD)*
- **Room Dimensions (L × W × H):** *(TBD)*

| Date | Stage / Snapshot Name | DC Offset (L/R) | Bias (L/R) | Hum Peak (50/60 vs 100/120 Hz) | Low-Vol L/R Delta | THD @ 1 kHz | Notes / Parts Replaced |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| *(YYYY-MM-DD)* | Pre-Service Baseline | — | — | — | — | — | Initial acoustic triage |
