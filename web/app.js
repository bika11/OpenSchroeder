import { RoomDollhouse3D } from "./dollhouse3d.js";

const RING_CIRC = 2 * Math.PI * 82;
const $ = (id) => document.getElementById(id);

const state = {
  step: "setup",
  session: null,
  scan: null,
  activeRunId: null,
  runs: [],
  pwLiveActive: false,
  activeExportFormat: "pipewire",
  activeExportArtifact: null,
  dollhouse: null,
  ghostSpeaker: null,
  placementHistory: [],
  treatmentPlan: null,
};

async function postJson(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json();
}

function downloadText(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

// ---------------------------------------------------------------------------
// Navigation: 4 clean steps + quarantined 3D & Lab tab
// ---------------------------------------------------------------------------
function goToStep(step) {
  state.step = step;
  const isLab = step === "lab";
  $("view-magic").classList.toggle("is-active", !isLab);
  $("view-lab").classList.toggle("is-active", isLab);
  $("btnToggleLab").classList.toggle("is-active", isLab);

  document.querySelectorAll(".pill[data-step]").forEach((p) => {
    const active = p.dataset.step === step;
    p.classList.toggle("is-active", active);
    p.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".studio-step").forEach((s) => {
    s.classList.toggle("is-active", s.id === `step-${step}`);
  });

  if (step === "findings") {
    drawFrPlot(state.scan);
  } else if (step === "apply") {
    loadExportPreview(state.activeExportFormat);
    refreshPipeWireStatus();
  } else if (step === "lab") {
    refreshModalHeatmap();
    if (!state.treatmentPlan) fetchTreatmentPlan();
  }
}

// ---------------------------------------------------------------------------
// Health & Persistent Session Loading
// ---------------------------------------------------------------------------
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    $("serverStatus").textContent = `Ready · v${data.version} · ${data.audio_devices_count} audio devices`;
    $("backendLabel").textContent = data.backend === "live" ? "Live Audio" : "Virtual Rig";
  } catch (_) {
    $("serverStatus").textContent = "Server offline";
  }
}

async function loadSession() {
  try {
    const res = await fetch("/api/setup");
    if (!res.ok) return;
    const sess = await res.json();
    state.session = sess;
    state.runs = sess.runs || [];
    state.activeRunId = sess.active_run_id || null;
    applyRoomUI(sess.room);
    if ($("gearNotesInput")) $("gearNotesInput").value = sess.gear_notes || "";
    const d = sess.current_dials || {};
    $("hasToneControls").checked = Boolean(d.has_tone_controls);
    $("currBassDb").value = String(d.bass_db ?? 0);
    $("currTrebleDb").value = String(d.treble_db ?? 0);
    if (d.sub_gain_db != null) $("currSubGainDb").value = String(d.sub_gain_db);
    if (d.sub_crossover_hz != null) $("currSubXoverHz").value = String(d.sub_crossover_hz);
    toggleDialVisibility();
    renderPhotos(sess.photos || []);
    if (sess.imported_eq) {
      $("importSummary").textContent = sess.imported_eq.summary;
    }
    applyMicCalUI(sess.mic_cal || null);
    applyPlaybackSourceUI(sess.playback_source || "laptop");
    renderRunsList();
    const activeRun = state.runs.find((r) => r.id === state.activeRunId);
    if (activeRun && activeRun.scan) {
      applyScan(activeRun.scan);
    } else {
      updateProvenance(null);
      drawFrPlot(null);
    }
  } catch (err) {
    console.warn("Session load failed", err);
  }
}

function applyRoomUI(room) {
  if (!room) return;
  document.querySelectorAll(".spk-chip").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.spk === room.speaker_type);
  });
  $("roomLx").value = String(room.lx);
  $("roomLy").value = String(room.ly);
  $("roomLz").value = String(room.lz);
  $("spkX").value = String(room.speaker[0]);
  $("spkY").value = String(room.speaker[1]);
  $("micX").value = String(room.mic[0]);
  $("micY").value = String(room.mic[1]);
  $("roomDimsStatus").textContent = room.geometry_measured
    ? `Measured: ${room.lx} × ${room.ly} × ${room.lz} m`
    : "Not measured yet";
  toggleDialVisibility(room.speaker_type);
}

function toggleDialVisibility(spkType) {
  const activeType =
    spkType ||
    (document.querySelector(".spk-chip.is-active")?.dataset.spk ?? "bookshelf");
  const isLaptop = activeType === "laptop";
  const hasSub = activeType === "subwoofer";
  $("currentDialsBox").hidden = isLaptop;
  $("dialsInputsRow").hidden = isLaptop || !$("hasToneControls").checked;
  $("subInputsRow").hidden = !hasSub;
}

function applyMicCalUI(cal) {
  if (cal) {
    $("micCalSummary").textContent = cal.summary;
    $("btnClearMicCal").hidden = false;
  } else {
    $("micCalSummary").textContent = "Uncalibrated mic — phone sweeps skip bass below 100 Hz.";
    $("btnClearMicCal").hidden = true;
  }
}

function getPlaybackSource() {
  return document.querySelector(".src-chip.is-active")?.dataset.src || "laptop";
}

function applyPlaybackSourceUI(source) {
  const src = source === "external_analog" ? "external_analog" : "laptop";
  document.querySelectorAll(".src-chip").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.src === src);
  });
  const isAnalog = src === "external_analog";
  if ($("analogGuidanceBox")) $("analogGuidanceBox").hidden = !isAnalog;
  if ($("applySourceNote")) {
    $("applySourceNote").textContent = isAnalog
      ? "Optional: this filter only applies to music played from this laptop (not external analog inputs)."
      : "Instantly routes laptop audio through your measured filter with no restart. Turn it off anytime to restore unmodified speakers.";
  }
  if ($("verifyPromptText")) {
    $("verifyPromptText").textContent = isAnalog
      ? "After adjusting your amp dials or moving your speakers, run one more sweep to verify the physical change."
      : "With the filter live, run one more sweep to compare your real room before and after.";
  }
  if ($("btnVerifyAfter")) {
    $("btnVerifyAfter").textContent = isAnalog
      ? "🎯 Measure Again After Physical Change"
      : "🎯 Measure Again With Filter ON";
  }
}

async function handleMicCalUpload(file) {
  if (!file) return;
  $("micCalSummary").textContent = "Reading calibration file...";
  try {
    const content = await file.text();
    const cal = await postJson("/api/setup/mic-cal", { filename: file.name, content });
    if (state.session) state.session.mic_cal = cal;
    applyMicCalUI(cal);
  } catch (err) {
    $("micCalSummary").textContent = `Could not load calibration: ${err.message}`;
  }
}

async function clearMicCal() {
  await fetch("/api/setup/mic-cal", { method: "DELETE" });
  if (state.session) state.session.mic_cal = null;
  applyMicCalUI(null);
}

// ---------------------------------------------------------------------------
// Step 1: Photo Upload + Offline OCR, Gear Setup & Settings Import
// ---------------------------------------------------------------------------
async function handlePhotoUpload(file) {
  if (!file) return;
  $("photoStatus").textContent = "Uploading & reading printed labels offline...";
  try {
    const dataUrl = await new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(String(r.result));
      r.onerror = reject;
      r.readAsDataURL(file);
    });
    const photo = await postJson("/api/setup/photo", {
      filename: file.name,
      tag: $("photoTagSelect").value,
      data_base64: dataUrl,
    });
    state.session = state.session || { photos: [] };
    state.session.photos = [...(state.session.photos || []), photo];
    renderPhotos(state.session.photos);
    $("photoStatus").textContent = photo.ocr_status;
  } catch (err) {
    $("photoStatus").textContent = `Upload failed: ${err.message}`;
  }
}

function renderPhotos(photos) {
  const grid = $("photoGallery");
  grid.innerHTML = "";
  photos.forEach((p) => {
    const card = document.createElement("div");
    card.className = "photo-card";
    const img = document.createElement("img");
    img.src = `/api/setup/photo/${encodeURIComponent(p.id)}`;
    img.alt = p.filename;

    const meta = document.createElement("div");
    meta.className = "photo-meta";
    const tag = document.createElement("span");
    tag.className = "photo-tag";
    tag.textContent = p.tag;

    const name = document.createElement("strong");
    name.textContent = p.filename;

    const dims = document.createElement("div");
    dims.className = "muted-small";
    dims.textContent = `${p.width && p.height ? `${p.width}×${p.height} · ` : ""}${Math.round(p.size_bytes / 1024)} KB`;

    const ocr = document.createElement("div");
    ocr.className = "muted-small";
    const found = [...(p.detected_brands || []), ...(p.detected_controls || [])];
    ocr.textContent = found.length ? `Spotted: ${found.join(", ")}` : p.ocr_status;

    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-ghost btn-sm";
    del.textContent = "Remove";
    del.addEventListener("click", async () => {
      await fetch(`/api/setup/photo/${encodeURIComponent(p.id)}`, { method: "DELETE" });
      state.session.photos = state.session.photos.filter((x) => x.id !== p.id);
      renderPhotos(state.session.photos);
    });

    meta.append(tag, name, dims, ocr, del);
    card.append(img, meta);
    grid.appendChild(card);
  });
}

async function saveSetup(includeDims = false) {
  const spkType = document.querySelector(".spk-chip.is-active")?.dataset.spk ?? "bookshelf";
  const body = {
    speaker_type: spkType,
    playback_source: getPlaybackSource(),
    gear_notes: $("gearNotesInput").value.trim(),
    current_dials: {
      has_tone_controls: $("hasToneControls").checked,
      bass_db: parseFloat($("currBassDb").value || "0"),
      treble_db: parseFloat($("currTrebleDb").value || "0"),
      sub_gain_db: spkType === "subwoofer" ? parseFloat($("currSubGainDb").value || "0") : null,
      sub_crossover_hz: spkType === "subwoofer" ? parseFloat($("currSubXoverHz").value || "80") : null,
    },
  };
  if (includeDims) {
    body.lx = parseFloat($("roomLx").value || "4.8");
    body.ly = parseFloat($("roomLy").value || "6.0");
    body.lz = parseFloat($("roomLz").value || "2.7");
    body.speaker = [parseFloat($("spkX").value || "1.15"), parseFloat($("spkY").value || "1.14"), 1.05];
    body.mic = [parseFloat($("micX").value || "3.22"), parseFloat($("micY").value || "2.04"), 1.05];
    body.geometry_measured = true;
  }
  try {
    const sess = await postJson("/api/setup", body);
    state.session = sess;
    applyRoomUI(sess.room);
    $("setupSaveFeedback").textContent = includeDims ? "Saved real room measurements." : "Setup saved.";
  } catch (err) {
    $("setupSaveFeedback").textContent = `Could not save: ${err.message}`;
  }
}

async function handleImportFile(file) {
  if (!file) return;
  $("importSummary").textContent = "Reading file...";
  try {
    const content = await file.text();
    const resp = await postJson("/api/setup/import", { filename: file.name, content });
    $("importSummary").textContent = resp.message;
    if (resp.imported_run) {
      await refreshRuns();
      applyScan(resp.imported_run.scan);
    }
  } catch (err) {
    $("importSummary").textContent = `Import failed: ${err.message}`;
  }
}

// ---------------------------------------------------------------------------
// Step 2: Repeatable Deterministic Sweeps (Phone Mic ESS & Laptop Mic ESS)
// ---------------------------------------------------------------------------
async function refreshRuns() {
  try {
    const res = await fetch("/api/runs");
    if (!res.ok) return;
    const data = await res.json();
    state.runs = data.runs || [];
    state.activeRunId = data.active_run_id || null;
    renderRunsList();
  } catch (_) {}
}

function renderRunsList() {
  const list = $("runsList");
  $("runCountBadge").textContent = `${state.runs.length} ${state.runs.length === 1 ? "run" : "runs"}`;
  if (!state.runs.length) {
    list.innerHTML = `<div class="empty-state">No real measurements saved yet. Run your first sweep on the left.</div>`;
    return;
  }
  list.innerHTML = "";
  [...state.runs].reverse().forEach((run) => {
    const row = document.createElement("div");
    row.className = `run-row ${run.id === state.activeRunId ? "is-active" : ""}`;
    const main = document.createElement("div");
    main.className = "run-row-main";
    const title = document.createElement("strong");
    title.textContent = run.label;
    const m = run.metrics || {};
    const meta = document.createElement("div");
    meta.className = "run-row-meta";
    const parts = [`Err ±${(m.rms_error_before_db ?? 0).toFixed(1)} dB`];
    if (m.snr_db != null) parts.push(`SNR ${m.snr_db.toFixed(1)} dB`);
    if (m.rms_error_verified_db != null) parts.push(`Verified ±${m.rms_error_verified_db.toFixed(1)} dB`);
    meta.textContent = parts.join(" · ");
    main.append(title, meta);

    if (m.repeatability_rms_db != null) {
      const badge = document.createElement("span");
      const cls = m.repeatability_rms_db <= 1.5 ? "rep-good" : m.repeatability_rms_db <= 3.0 ? "rep-warn" : "rep-bad";
      badge.className = `rep-badge ${cls}`;
      badge.textContent = `Repeat ±${m.repeatability_rms_db.toFixed(1)} dB`;
      main.appendChild(badge);
    }
    if (m.trust_status) {
      const tb = document.createElement("span");
      tb.className = `trust-badge trust-${m.trust_status}`;
      tb.textContent = trustLabel(m.trust_status);
      tb.title = m.trust_note || "";
      main.appendChild(tb);
    }

    const actions = document.createElement("div");
    actions.className = "btn-row";
    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-ghost btn-sm";
    del.textContent = "×";
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      await fetch(`/api/runs/${encodeURIComponent(run.id)}`, { method: "DELETE" });
      await refreshRuns();
    });
    actions.appendChild(del);

    row.addEventListener("click", async () => {
      const selected = await postJson(`/api/runs/${encodeURIComponent(run.id)}/select`, {});
      state.activeRunId = selected.id;
      applyScan(selected.scan);
      renderRunsList();
    });
    row.append(main, actions);
    list.appendChild(row);
  });
}

async function runPhoneSweep(isVerification = false) {
  const note = $("measureNote");
  const btn = $("btnBrowserMic");
  const meterFill = $("micLevelFill");
  const meterLabel = $("micLevelLabel");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    note.textContent = "Browser mic access requires localhost or HTTPS.";
    return;
  }
  btn.disabled = true;
  $("captureStatus").textContent = "Requesting mic...";
  note.textContent = isVerification ? "Running verification sweep with filter ON..." : "Hold phone still at ear height...";

  let sr = 48000;
  let merged = null;
  let voiceDspDisabled = false;
  let probeStarted = false;

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const settings = stream.getAudioTracks()[0]?.getSettings?.() || {};
    voiceDspDisabled =
      settings.echoCancellation === false ||
      settings.noiseSuppression === false ||
      settings.autoGainControl === false;

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    if (ctx.state === "suspended") await ctx.resume();
    sr = ctx.sampleRate;
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    const chunks = [];
    let total = 0;
    const silenceSamples = Math.round(sr * 1.0);
    const targetSamples = Math.round(sr * 4.8);
    let triggeredProbe = false;

    $("captureStatus").textContent = "1 s silence check...";
    note.textContent = "Stay quiet for 1 second while we measure background noise...";

    await new Promise((resolve) => {
      proc.onaudioprocess = (ev) => {
        const ch = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(ch));
        total += ch.length;

        let sumSq = 0;
        let peak = 0;
        for (let i = 0; i < ch.length; i++) {
          const a = Math.abs(ch[i]);
          if (a > peak) peak = a;
          sumSq += ch[i] * ch[i];
        }
        const rmsDb = 20 * Math.log10(Math.max(Math.sqrt(sumSq / ch.length), 1e-5));
        const pctMeter = Math.max(2, Math.min(100, Math.round(((rmsDb + 60) / 58) * 100)));
        meterFill.style.width = `${pctMeter}%`;
        meterFill.classList.toggle("is-quiet", rmsDb < -48);
        meterFill.classList.toggle("is-hot", peak > 0.92);
        meterLabel.textContent = peak > 0.92 ? "Too loud" : rmsDb < -48 ? "Quiet" : "Good";

        if (!triggeredProbe && total >= silenceSamples) {
          triggeredProbe = true;
          $("captureStatus").textContent = "Playing sweep...";
          note.textContent = "Hold steady — playing deterministic tone sweep from laptop...";
          postJson("/api/live/probe/start", {
            kind: "ess",
            keep_filter_active: Boolean(isVerification),
          })
            .then(() => { probeStarted = true; })
            .catch(() => {});
        }

        const pct = Math.min(100, Math.round((total / targetSamples) * 100));
        $("capturePct").textContent = `${pct}%`;
        $("captureRingArc").style.strokeDashoffset = (RING_CIRC * (1 - pct / 100)).toFixed(2);
        if (total >= targetSamples) resolve();
      };
      src.connect(proc);
      proc.connect(silentGain);
      silentGain.connect(ctx.destination);
    });

    proc.disconnect();
    silentGain.disconnect();
    src.disconnect();
    stream.getTracks().forEach((t) => t.stop());
    await ctx.close();

    merged = new Float32Array(total);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.length;
    }
  } catch (err) {
    note.textContent = `Mic error: ${err?.name || err?.message || "check permissions"}`;
    btn.disabled = false;
    return;
  } finally {
    if (probeStarted) postJson("/api/live/probe/stop", {}).catch(() => {});
  }

  try {
    note.textContent = "Analyzing deterministic sweep...";
    const compact = new Array(merged.length);
    for (let i = 0; i < merged.length; i++) compact[i] = Math.round(merged[i] * 1e5) / 1e5;
    const resp = await postJson("/api/live/analyze-pcm", {
      sample_rate: sr,
      mode: "ess",
      silence_s: 1.0,
      pcm_mic: compact,
      voice_dsp_disabled: voiceDspDisabled,
      is_verification: Boolean(isVerification),
    });
    applyScan(resp.scan);
    await refreshRuns();
    $("captureStatus").textContent = isVerification ? "Verified live!" : "Sweep saved!";
    note.textContent = resp.warnings.length ? resp.warnings[0] : "Saved real sweep. Run a second sweep to check repeatability.";
    if (isVerification) $("verifyNote").textContent = "Verification sweep complete — real before/after updated above.";
  } catch (err) {
    note.textContent = `Analysis failed: ${err.message}`;
  } finally {
    meterFill.style.width = "0%";
    meterLabel.textContent = "Done";
    btn.disabled = false;
  }
}

function trustLabel(status) {
  switch (status) {
    case "trusted": return "Trusted";
    case "unconfirmed": return "Run 2nd Sweep";
    case "low_snr": return "Too Noisy";
    case "unrepeatable": return "Not Repeatable";
    default: return "Unchecked";
  }
}

async function runLaptopSweep(keepFilterActive = false, isVerification = false) {
  const btn = $("btnLaptopSweep");
  const note = $("measureNote");
  btn.disabled = true;
  const verifyMode = Boolean(keepFilterActive || isVerification);
  $("captureStatus").textContent = verifyMode ? "Verifying live..." : "Running sweep...";
  note.textContent = "Measuring 0.8 s silence floor + 2.5 s deterministic sweep on laptop...";
  try {
    const resp = await postJson("/api/live/capture-sweep", {
      keep_filter_active: Boolean(keepFilterActive),
      is_verification: Boolean(isVerification),
    });
    applyScan(resp.scan);
    await refreshRuns();
    $("capturePct").textContent = "100%";
    $("captureRingArc").style.strokeDashoffset = "0";
    $("captureStatus").textContent = verifyMode ? "Verified live!" : "Sweep saved!";
    const m = resp.scan?.metrics || {};
    note.textContent = m.trust_note ? `${resp.message} ${m.trust_note}` : resp.message;
    if (verifyMode) $("verifyNote").textContent = m.trust_note ? `${resp.message} ${m.trust_note}` : resp.message;
  } catch (err) {
    note.textContent = `Laptop sweep failed: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Step 3: Honest dB/Hz Findings, Target Sliders & Filter Table
// ---------------------------------------------------------------------------
function updateProvenance(scan) {
  const el = $("provenanceBanner");
  el.classList.remove("is-empty", "is-measured", "is-verified", "is-simulated");
  if (!scan) {
    el.classList.add("is-empty");
    el.textContent = "Not measured yet — start with Step 1 (optional photo & speakers), then run a sweep in Step 2.";
  } else if (scan.verified_mag_db) {
    el.classList.add("is-verified");
    const m = scan.metrics || {};
    el.textContent = `✅ VERIFIED LIVE · Error ±${(m.rms_error_before_db ?? 0).toFixed(1)} dB → ±${(m.rms_error_verified_db ?? 0).toFixed(1)} dB (measured with filter ON)`;
  } else if (scan.is_simulated || scan.data_source === "simulated_demo") {
    el.classList.add("is-simulated");
    el.textContent = "⚠️ SIMULATED DEMO DATA — Virtual testbench room (not your real room).";
  } else if (scan.data_source === "imported_rew") {
    el.classList.add("is-measured");
    el.textContent = "✅ IMPORTED MEASUREMENT — REW frequency response loaded from your file.";
  } else if (scan.data_source === "measured_laptop_sweep") {
    el.classList.add("is-measured");
    el.textContent = "✅ MEASURED LIVE · Deterministic Laptop Sweep.";
  } else if (scan.data_source === "measured_phone_sweep") {
    el.classList.add("is-measured");
    el.textContent = "✅ MEASURED LIVE · Deterministic Phone Sweep.";
  } else {
    el.classList.add("is-measured");
    el.textContent = "✅ MEASURED LIVE · Phone Mic capture.";
  }
}

function applyScan(scan) {
  state.scan = scan;
  updateProvenance(scan);
  $("btnVerifyAfter").disabled = Boolean(!scan || scan.is_simulated);

  const m = scan.metrics || {};
  $("metricRmsErr").textContent =
    m.rms_error_before_db != null
      ? `±${m.rms_error_before_db.toFixed(1)} → ±${m.rms_error_predicted_db.toFixed(1)} dB`
      : "—";
  $("metricRmsSub").textContent =
    m.rms_error_verified_db != null
      ? `Verified live: ±${m.rms_error_verified_db.toFixed(1)} dB`
      : "Predicted after filter";

  $("metricPeakDip").textContent =
    m.worst_peak_db != null ? `${m.worst_peak_db >= 0 ? "+" : ""}${m.worst_peak_db.toFixed(1)} / ${m.worst_dip_db.toFixed(1)} dB` : "—";
  $("metricPeakDipSub").textContent =
    m.worst_peak_hz != null ? `Peak @ ${Math.round(m.worst_peak_hz)} Hz · Dip @ ${Math.round(m.worst_dip_hz)} Hz` : "—";

  const snrStr = m.snr_db != null ? `SNR ${m.snr_db.toFixed(1)} dB` : "SNR —";
  const repStr = m.repeatability_rms_db != null ? `±${m.repeatability_rms_db.toFixed(1)} dB` : "Run 2× to check";
  $("metricSnrRep").textContent = `${snrStr} · ${repStr}`;
  $("metricNoiseSub").textContent =
    m.noise_floor_dbfs != null ? `Noise floor: ${m.noise_floor_dbfs.toFixed(1)} dBFS` : "Noise floor: —";

  $("metricFilterCost").textContent = `Filter cost: ${(scan.biquads || []).length} bands · ${scan.preamp_db.toFixed(1)} dB headroom · Range ${m.f_min_hz != null ? `${Math.round(m.f_min_hz)}–${Math.round(m.f_max_hz)} Hz` : "—"}`;
  $("metricTrustStatus").textContent = m.trust_status ? trustLabel(m.trust_status) : "Unchecked";
  $("metricTrustNote").textContent = m.trust_note || "Run two sweeps to verify repeatability.";
  $("uncalBassBanner").hidden = !m.uncalibrated_low_bass;

  // Verify proof box + honest significance verdict
  $("proofBeforeDb").textContent = m.rms_error_before_db != null ? `±${m.rms_error_before_db.toFixed(1)} dB` : "—";
  $("proofPredDb").textContent = m.rms_error_predicted_db != null ? `±${m.rms_error_predicted_db.toFixed(1)} dB` : "—";
  $("proofVerifiedDb").textContent = m.rms_error_verified_db != null ? `±${m.rms_error_verified_db.toFixed(1)} dB` : "Run verify sweep";
  const vv = $("verifyVerdict");
  vv.classList.remove("is-good", "is-warn");
  if (m.rms_error_verified_db != null) {
    vv.hidden = false;
    const delta = m.verification_delta_db ?? (m.rms_error_before_db - m.rms_error_verified_db);
    if (m.verification_significant) {
      vv.classList.add("is-good");
      vv.textContent = `Verified real improvement: ${delta.toFixed(1)} dB closer to target (larger than run-to-run variation).`;
    } else {
      vv.classList.add("is-warn");
      const why = m.trust_status === "low_snr"
        ? "signal was too close to room noise"
        : m.trust_status === "unrepeatable"
        ? "back-to-back sweeps differed too much"
        : `change (${delta >= 0 ? "+" : ""}${delta.toFixed(1)} dB) is within normal run-to-run variation`;
      vv.textContent = `Inconclusive — ${why}. Quiet the room and re-verify before trusting this change.`;
    }
  } else {
    vv.hidden = true;
  }

  // Filter table
  const tbody = $("filterTableBody");
  tbody.innerHTML = (scan.biquads || [])
    .map(
      (b, i) =>
        `<tr><td>${i + 1}</td><td>${Math.round(b.freq_hz)}</td><td>${b.gain_db >= 0 ? "+" : ""}${b.gain_db.toFixed(1)}</td><td>${b.q.toFixed(2)}</td><td>${b.kind}</td></tr>`
    )
    .join("") || `<tr><td colspan="5">No filter bands generated.</td></tr>`;

  // Concrete recommendations (plus current -> recommended dial delta when applicable)
  const list = $("findingsChangesList");
  list.innerHTML = "";
  const dials = state.session?.current_dials;
  const knobs = scan.magic?.analog_knobs;
  const spkType = state.session?.room?.speaker_type || "bookshelf";
  if (dials?.has_tone_controls && spkType !== "laptop" && knobs) {
    const dc = document.createElement("div");
    dc.className = "change-card";
    dc.innerHTML = `<h4>Amp Tone Dials (Current → Recommended)</h4><p>Bass: ${dials.bass_db >= 0 ? "+" : ""}${dials.bass_db} → ${knobs.bass_notch_db >= 0 ? "+" : ""}${knobs.bass_notch_db} dB · Treble: ${dials.treble_db >= 0 ? "+" : ""}${dials.treble_db} → ${knobs.treble_notch_db >= 0 ? "+" : ""}${knobs.treble_notch_db} dB</p>`;
    list.appendChild(dc);
  }
  (scan.action_plan?.actions || []).forEach((a) => {
    const card = document.createElement("div");
    card.className = "change-card";
    const h = document.createElement("h4");
    h.textContent = `${a.title} (${a.impact_label})`;
    const p = document.createElement("p");
    p.textContent = a.detail;
    card.append(h, p);
    list.appendChild(card);
  });

  drawFrPlot(scan);
}

function drawFrPlot(data) {
  const canvas = $("studioFrCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!data || !data.freqs_hz || !data.freqs_hz.length) {
    ctx.fillStyle = "rgba(154,164,178,0.85)";
    ctx.font = "15px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No real measurement yet — run a sweep in Step 2.", W / 2, H / 2);
    return;
  }

  const padL = 48, padR = 20, padT = 18, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;
  const logMin = Math.log10(20), logMax = Math.log10(18000);
  const dbMin = -20, dbMax = 16;
  const fx = (f) => padL + ((Math.log10(Math.max(20, Math.min(18000, f))) - logMin) / (logMax - logMin)) * pw;
  const dy = (db) => padT + ((dbMax - Math.max(dbMin, Math.min(dbMax, db))) / (dbMax - dbMin)) * ph;

  ctx.strokeStyle = "rgba(255,255,255,0.07)";
  ctx.lineWidth = 1;
  ctx.font = "11px monospace";
  ctx.fillStyle = "rgba(154,164,178,0.85)";
  ctx.textAlign = "center";
  [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].forEach((f) => {
    const x = fx(f);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
    ctx.fillText(f >= 1000 ? `${f / 1000}k` : `${f}`, x, H - 12);
  });
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  [-15, -10, -5, 0, 5, 10, 15].forEach((db) => {
    const y = dy(db);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(`${db > 0 ? "+" : ""}${db}`, padL - 8, y);
  });

  const drawLine = (vals, color, width, dash = []) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    data.freqs_hz.forEach((f, i) => {
      const x = fx(f), y = dy(vals[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawLine(data.mag_db, "#64748b", 2.0);
  drawLine(data.target_db, "#f5a623", 1.8, [6, 5]);
  drawLine(data.corrected_db, "#2dd4bf", 2.3, [3, 3]);
  if (Array.isArray(data.verified_mag_db) && data.verified_mag_db.length === data.freqs_hz.length) {
    drawLine(data.verified_mag_db, "#4ade80", 2.8);
  }
}

async function applyTargetTune() {
  const bass_db = parseFloat($("targetBassSlider").value);
  const tilt_db_oct = parseFloat($("targetTiltSlider").value);
  const resp = await postJson("/api/target/tune", { bass_db, tilt_db_oct });
  if (resp.updated_scan) applyScan(resp.updated_scan);
}

// ---------------------------------------------------------------------------
// Step 4: Live PipeWire Filter, Verify Pass & 8-Target Export
// ---------------------------------------------------------------------------
async function refreshPipeWireStatus() {
  try {
    const res = await fetch("/api/pipewire/status");
    const st = await res.json();
    state.pwLiveActive = Boolean(st.live_active);
    $("pwStatusPill").textContent = st.live_active
      ? `LIVE (${st.band_count} bands)`
      : st.applied
      ? `Saved (${st.band_count} bands)`
      : "Off";
  } catch (_) {}
}

async function applyPipeWire() {
  const st = await postJson("/api/pipewire/apply", {});
  $("pwApplyFeedback").textContent = st.message;
  refreshPipeWireStatus();
}

async function bypassPipeWire() {
  const st = await postJson("/api/pipewire/bypass", {});
  $("pwApplyFeedback").textContent = st.message;
  refreshPipeWireStatus();
}

async function runVerifyAfter() {
  if (!state.scan || state.scan.is_simulated) return;
  const isAnalog = getPlaybackSource() === "external_analog";
  if (state.scan.data_source === "measured_laptop_sweep") {
    await runLaptopSweep(!isAnalog, true);
  } else {
    await runPhoneSweep(true);
  }
}

// ---------------------------------------------------------------------------
// Blind A/B Listening Test (5 Randomized Trials)
// ---------------------------------------------------------------------------
async function abStart() {
  const isAnalog = getPlaybackSource() === "external_analog";
  const mode = isAnalog ? "stem" : undefined;
  const res = await postJson("/api/ab/start", mode ? { mode } : {});
  $("abProgressBadge").textContent = `Trial ${res.current_trial} / ${res.total_trials}`;
  $("btnAbListenA").disabled = false;
  $("btnAbListenB").disabled = false;
  $("btnAbListenA").classList.remove("is-ab-active");
  $("btnAbListenB").classList.remove("is-ab-active");
  $("abVoteRow").hidden = false;
  $("abVerdictBox").hidden = true;
  $("abAudioPlayer").hidden = res.mode !== "stem";
}

async function abListen(choice) {
  const res = await postJson("/api/ab/listen", { choice });
  $("btnAbListenA").classList.toggle("is-ab-active", choice === "A");
  $("btnAbListenB").classList.toggle("is-ab-active", choice === "B");
  if (res.stem_url) {
    const player = $("abAudioPlayer");
    player.hidden = false;
    player.src = res.stem_url;
    player.play().catch(() => {});
  }
}

async function abVote(preferred) {
  const res = await postJson("/api/ab/vote", { preferred });
  $("btnAbListenA").classList.remove("is-ab-active");
  $("btnAbListenB").classList.remove("is-ab-active");
  if (res.finished) {
    $("abProgressBadge").textContent = "Complete";
    $("btnAbListenA").disabled = true;
    $("btnAbListenB").disabled = true;
    $("abVoteRow").hidden = true;
    const box = $("abVerdictBox");
    box.hidden = false;
    box.classList.remove("is-good", "is-warn");
    box.classList.add(res.p_value != null && res.p_value < 0.05 && res.filtered_wins > res.raw_wins ? "is-good" : "is-warn");
    box.textContent = res.verdict || "Test finished.";
  } else {
    $("abProgressBadge").textContent = `Trial ${res.current_trial} / ${res.total_trials}`;
  }
}

async function loadExportPreview(format) {
  state.activeExportFormat = format;
  document.querySelectorAll("#exportFormatTabs .chip-btn").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.fmt === format);
  });
  try {
    const resp = await postJson("/api/export", { format });
    state.activeExportArtifact = resp;
    $("exportCodeViewer").textContent = resp.content;
  } catch (err) {
    $("exportCodeViewer").textContent = `Export failed: ${err.message}`;
  }
}

// ---------------------------------------------------------------------------
// Quarantined 3D & Lab Sandbox
// ---------------------------------------------------------------------------
async function refreshModalHeatmap() {
  const freqHz = parseFloat($("modalFreqSlider").value || "68");
  $("modalFreqReadout").textContent = Math.round(freqHz);
  const lx = parseFloat($("roomLx").value || "4.8");
  const ly = parseFloat($("roomLy").value || "6.0");
  const lz = parseFloat($("roomLz").value || "2.7");
  try {
    const data = await postJson("/api/modal-heatmap", { freq_hz: freqHz, lx, ly, lz });
    if (!state.dollhouse && $("dollhouse3dCanvas")) {
      state.dollhouse = new RoomDollhouse3D($("dollhouse3dCanvas"));
    }
    if (state.dollhouse) {
      state.dollhouse.setState({ heatmap: data, ghostSpeaker: state.ghostSpeaker, reflections: [] });
    }
    const c = $("modalHeatmapCanvas");
    const ctx = c.getContext("2d");
    const cw = c.width / data.nx, ch = c.height / data.ny;
    const span = Math.max(1e-6, data.max_db - data.min_db);
    for (let y = 0; y < data.ny; y++) {
      for (let x = 0; x < data.nx; x++) {
        const t = Math.max(0, Math.min(1, (data.grid[y][x] - data.min_db) / span));
        const r = Math.round(20 + 215 * t), g = Math.round(60 + 100 * (1 - Math.abs(t - 0.5) * 2)), b = Math.round(140 * (1 - t));
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x * cw, y * ch, cw + 0.8, ch + 0.8);
      }
    }
    $("nearestModesList").innerHTML = (data.nearest_modes || [])
      .map((m) => `<span class="mode-chip">(${m.nx},${m.ny},${m.nz}) ${m.freq_hz.toFixed(1)} Hz</span>`)
      .join("");
  } catch (_) {}
}

async function proposePlacementMove() {
  const resp = await postJson("/api/placement/step", {
    history: state.placementHistory,
    lx: parseFloat($("roomLx").value || "4.8"),
    ly: parseFloat($("roomLy").value || "6.0"),
    lz: parseFloat($("roomLz").value || "2.7"),
    preset: "hybrid",
  });
  state.placementHistory.push({ x: resp.next_x, y: resp.next_y, cost: resp.predicted_cost });
  state.ghostSpeaker = { x: resp.next_x, y: resp.next_y };
  $("placementStepNum").textContent = `Step ${Math.min(resp.step_number, 4)} / 4`;
  $("placementDirection").textContent = resp.direction_label;
  $("placementCoord").textContent = `Target: (${resp.next_x.toFixed(2)} m, ${resp.next_y.toFixed(2)} m)`;
  $("placementDetail").textContent = resp.move_instruction;
  refreshModalHeatmap();
}

async function fetchTreatmentPlan() {
  const plan = await postJson("/api/treatment/plan", {
    freq_hz: parseFloat($("treatFreq").value || "68"),
    thickness_cm: parseFloat($("treatThickness").value || "10"),
    prime: parseInt($("treatPrime").value || "7", 10),
  });
  state.treatmentPlan = plan;
  $("mikiStat").textContent = `α @ ${plan.freq_hz.toFixed(0)} Hz = ${plan.miki_alpha_at_target.toFixed(2)}`;
  $("helmholtzKv").innerHTML = `Slot: ${plan.helmholtz_slat.slot_width_mm} mm<br>Cavity: ${plan.helmholtz_slat.cavity_depth_cm} cm<br>Tuned: ${plan.helmholtz_slat.tuned_hz} Hz`;
  $("mlvKv").innerHTML = `Mass: ${plan.mlv_membrane.mass_kg_m2} kg/m²<br>Cavity: ${plan.mlv_membrane.cavity_depth_cm} cm<br>Tuned: ${plan.mlv_membrane.tuned_hz} Hz`;
  $("qrdKv").innerHTML = `QRD N=${plan.qrd.prime_n}<br>Depth: ${(plan.qrd.max_depth_m * 100).toFixed(1)} cm<br>Coiled: ${(plan.coiled_metamaterial.outer_thickness_m * 100).toFixed(1)} cm`;
}

// ---------------------------------------------------------------------------
// Wire Up Events & Boot Clean
// ---------------------------------------------------------------------------
function initEvents() {
  document.querySelectorAll("[data-step]").forEach((el) => {
    el.addEventListener("click", () => goToStep(el.dataset.step));
  });
  document.querySelectorAll("[data-goto]").forEach((el) => {
    el.addEventListener("click", () => goToStep(el.dataset.goto));
  });

  $("photoInput").addEventListener("change", (e) => handlePhotoUpload(e.target.files?.[0]));
  $("importInput").addEventListener("change", (e) => handleImportFile(e.target.files?.[0]));
  $("micCalInput").addEventListener("change", (e) => handleMicCalUpload(e.target.files?.[0]));
  $("btnClearMicCal").addEventListener("click", clearMicCal);
  $("hasToneControls").addEventListener("change", () => toggleDialVisibility());
  document.querySelectorAll(".spk-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".spk-chip").forEach((b) => b.classList.toggle("is-active", b === btn));
      toggleDialVisibility(btn.dataset.spk);
      saveSetup(false);
    });
  });
  document.querySelectorAll(".src-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPlaybackSourceUI(btn.dataset.src);
      saveSetup(false);
    });
  });
  $("btnSaveSetup").addEventListener("click", () => saveSetup(false));
  $("btnSaveRealRoom").addEventListener("click", () => saveSetup(true));

  $("btnBrowserMic").addEventListener("click", () => runPhoneSweep(false));
  $("btnLaptopSweep").addEventListener("click", () => runLaptopSweep(false));
  $("btnVerifyAfter").addEventListener("click", runVerifyAfter);

  $("btnAbStart").addEventListener("click", abStart);
  $("btnAbListenA").addEventListener("click", () => abListen("A"));
  $("btnAbListenB").addEventListener("click", () => abListen("B"));
  $("btnAbPreferA").addEventListener("click", () => abVote("A"));
  $("btnAbSame").addEventListener("click", () => abVote("same"));
  $("btnAbPreferB").addEventListener("click", () => abVote("B"));

  $("targetBassSlider").addEventListener("input", (e) => {
    $("targetBassVal").textContent = `${parseFloat(e.target.value) >= 0 ? "+" : ""}${parseFloat(e.target.value).toFixed(1)}`;
  });
  $("targetTiltSlider").addEventListener("input", (e) => {
    $("targetTiltVal").textContent = `${parseFloat(e.target.value).toFixed(1)}`;
  });
  $("btnApplyTarget").addEventListener("click", applyTargetTune);

  $("btnPwApply").addEventListener("click", applyPipeWire);
  $("btnPwBypass").addEventListener("click", bypassPipeWire);

  document.querySelectorAll("#exportFormatTabs .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadExportPreview(btn.dataset.fmt));
  });
  $("btnExportDownload").addEventListener("click", () => {
    if (state.activeExportArtifact) downloadText(state.activeExportArtifact.filename, state.activeExportArtifact.content);
  });
  $("btnExportCopy").addEventListener("click", async () => {
    if (state.activeExportArtifact && navigator.clipboard) {
      await navigator.clipboard.writeText(state.activeExportArtifact.content);
      $("btnExportCopy").textContent = "Copied!";
      setTimeout(() => ($("btnExportCopy").textContent = "Copy"), 1200);
    }
  });

  $("modalFreqSlider").addEventListener("input", refreshModalHeatmap);
  $("btnDollhouseReset").addEventListener("click", () => state.dollhouse?.resetView());
  $("btnPlacementStep").addEventListener("click", proposePlacementMove);
  $("btnPlacementReset").addEventListener("click", () => { state.placementHistory = []; state.ghostSpeaker = null; $("placementStepNum").textContent = "Step 0 / 4"; });
  $("btnComputeTreatment").addEventListener("click", fetchTreatmentPlan);
  $("btnDownloadStl").addEventListener("click", () => state.treatmentPlan && downloadText("qrd.stl", state.treatmentPlan.qrd_stl));
  $("btnDownloadScad").addEventListener("click", () => state.treatmentPlan && downloadText("qrd.scad", state.treatmentPlan.qrd_openscad));
  $("btnDownloadCoiled").addEventListener("click", () => state.treatmentPlan && downloadText("coiled.scad", state.treatmentPlan.coiled_openscad));
  $("btnRunSandboxDemo").addEventListener("click", async () => {
    $("sandboxStatus").textContent = "Running simulated virtual testbench...";
    const data = await postJson("/api/virtual/scan", { inject_bark: true, drift_ppm: 47, inject_rattle: true });
    applyScan(data);
    $("sandboxStatus").textContent = `Simulated demo complete (bark frames skipped: ${data.bark_quarantined_frames}, drift: ${data.drift_ppm} ppm). Switch to Step 3 to inspect.`;
  });
}

initEvents();
checkHealth();
loadSession();
refreshPipeWireStatus();
