import { RoomDollhouse3D } from "./dollhouse3d.js";

const state = {
  scan: null,
  compareMode: "before",
  pareto: null,
  placementHistory: [],
  preferenceChoices: [],
  currentPair: null,
  treatmentPlan: null,
  activeExportFormat: "pipewire",
  activeExportArtifact: null,
  activeStem: "walking_bass",
  audioEl: null,
  dollhouse: null,
  ghostSpeaker: null,
  ws: null,
  room: null,
  pwLiveActive: false,
  hasMeasured: false,
  hasCompared: false,
};

const GAUGE_CIRC = 2 * Math.PI * 92;
const RING_CIRC = 2 * Math.PI * 82;

const $ = (id) => document.getElementById(id);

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
// Tab Navigation
// ---------------------------------------------------------------------------
function initTabs() {
  document.querySelectorAll(".pill[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".pill[data-tab]").forEach((p) => {
        const active = p.dataset.tab === target;
        p.classList.toggle("is-active", active);
        p.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".view").forEach((v) => {
        v.classList.toggle("is-active", v.id === `view-${target}`);
      });
      if (target === "guided") {
        refreshModalHeatmap();
        if (!state.pareto) fetchPareto();
        if (!state.treatmentPlan) fetchTreatmentPlan();
      } else if (target === "pro") {
        if (state.scan) drawFrPlot(state.scan);
        loadExportPreview(state.activeExportFormat);
      }
    });
  });
}

// ---------------------------------------------------------------------------
// Health check
// ---------------------------------------------------------------------------
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    $("serverStatus").textContent = `Ready · v${data.version} · ${data.audio_devices_count} audio devices`;
    $("backendLabel").textContent = data.backend === "live" ? "Live Audio" : "Virtual Rig";
  } catch (err) {
    $("serverStatus").textContent = "Server offline";
    console.error(err);
  }
}

// ---------------------------------------------------------------------------
// Magic Mode rendering
// ---------------------------------------------------------------------------
function renderSoundScore() {
  if (!state.scan) return;
  const hasVerified = Boolean(state.scan.verified_score_after);
  if ($("btnCompareVerified")) {
    $("btnCompareVerified").hidden = !hasVerified;
    $("btnCompareVerified").disabled = !hasVerified;
  }
  if ($("btnVerifyAfter")) {
    $("btnVerifyAfter").disabled = Boolean(state.scan.is_simulated);
  }

  let card = state.scan.magic.sound_score;
  let caption = state.scan.is_simulated ? "Simulated demo (before)" : "Before (measured)";
  if (state.compareMode === "verified" && state.scan.verified_score_after) {
    card = state.scan.verified_score_after;
    caption = "After (verified live!)";
  } else if (state.compareMode === "after") {
    card = state.scan.magic.sound_score_after;
    caption = state.scan.is_simulated ? "Simulated demo (after)" : "After (predicted)";
  }

  const score = Math.round(card.score);
  $("magicScoreValue").textContent = score;
  $("magicScoreState").textContent = caption;

  const offset = GAUGE_CIRC * (1 - Math.max(0, Math.min(100, card.score)) / 100);
  $("scoreGaugeCircle").style.strokeDashoffset = offset.toFixed(2);

  const setBar = (fillId, valId, value) => {
    const rounded = Math.round(value);
    $(valId).textContent = `${rounded}`;
    $(fillId).style.width = `${Math.max(4, Math.min(100, rounded))}%`;
  };
  setBar("barBassFill", "barBassVal", card.bars.bass);
  setBar("barVocalsFill", "barVocalsVal", card.bars.vocals);
  setBar("barBalanceFill", "barBalanceVal", card.bars.balance);
  setBar("barClarityFill", "barClarityVal", card.bars.clarity);

  $("quickWinTitle").textContent = card.quick_win.title;
  $("quickWinAction").textContent = card.quick_win.action;
  $("quickWinGain").textContent = `Estimated boost: +${Math.round(card.quick_win.estimated_gain_points)} points`;
  $("magicAnalogTip").textContent = state.scan.magic.analog_knobs.summary;
  $("magicKnowledgePct").textContent =
    state.scan.room_knowledge_pct != null ? `${Math.round(state.scan.room_knowledge_pct)}%` : "—";
  $("magicBarkSkipped").textContent = `${state.scan.bark_quarantined_frames}`;
}

function updateProvenanceBanner(scan) {
  const el = $("provenanceBanner");
  if (!el) return;
  el.classList.remove("is-empty", "is-measured", "is-verified", "is-simulated");
  if (!scan) {
    el.classList.add("is-empty");
    el.textContent = "Not measured yet — pick your speaker type and tap Measure to capture real room data.";
  } else if (scan.verified_score_after) {
    el.classList.add("is-verified");
    const b = Math.round(scan.magic.sound_score.score);
    const v = Math.round(scan.verified_score_after.score);
    const d = v - b;
    el.textContent = `✅ VERIFIED LIVE · Before ${b} → Verified After ${v} (${d >= 0 ? "+" : ""}${d} pts measured with your mic!)`;
  } else if (scan.is_simulated || scan.data_source === "simulated_demo") {
    el.classList.add("is-simulated");
    el.textContent = "⚠️ SIMULATED DEMO DATA — Virtual test room (not your real room).";
  } else if (scan.data_source === "measured_laptop_sweep") {
    el.classList.add("is-measured");
    el.textContent = "✅ MEASURED LIVE · Laptop Sweep (real room response, echoes & rattle check).";
  } else {
    el.classList.add("is-measured");
    el.textContent = "✅ MEASURED LIVE · Phone Mic (level balance only — run a Laptop Sweep for echoes & rattles).";
  }
}

function updateMagicArrow(dxCm, dyCm) {
  const angleDeg = (Math.atan2(dxCm, dyCm) * 180) / Math.PI;
  const distCm = Math.round(Math.hypot(dxCm, dyCm));
  $("magicArrowGroup").setAttribute("transform", `rotate(${angleDeg.toFixed(1)} 40 40)`);
  $("magicMoveDelta").textContent = `${distCm} cm`;
}

// ---------------------------------------------------------------------------
// Real-time WebSocket Velvet Scan + Real DSP Scan
// ---------------------------------------------------------------------------
function runLiveVelvetScan() {
  const injectBark = $("toggleDogBark").checked;
  const injectRattle = $("proInjectRattle") ? $("proInjectRattle").checked : true;
  const driftPpm = $("proDriftPpm") ? parseFloat($("proDriftPpm").value || "47") : 47;

  const btn = $("btnVelvetScan");
  btn.disabled = true;
  btn.textContent = "Listening to your room...";

  const arc = $("captureRingArc");
  const svg = arc.closest("svg");
  svg.classList.add("is-scanning");
  arc.classList.remove("is-skip");
  arc.style.strokeDashoffset = RING_CIRC.toFixed(2);
  $("capturePct").textContent = "0%";
  $("captureStatus").textContent = "Starting soft room check...";

  if (state.ws) {
    try { state.ws.close(); } catch (_) {}
  }

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${location.host}/ws/live?inject_bark=${injectBark}&ticks=16`;
  const ws = new WebSocket(wsUrl);
  state.ws = ws;

  // Kick off the real Rust DSP scan in parallel so data lands cleanly as the ring finishes.
  const scanPromise = postJson("/api/virtual/scan", {
    inject_bark: injectBark,
    drift_ppm: driftPpm,
    inject_rattle: injectRattle,
  });

  ws.onmessage = async (event) => {
    const tick = JSON.parse(event.data);
    const offset = RING_CIRC * (1 - tick.progress_pct / 100);
    arc.style.strokeDashoffset = offset.toFixed(2);
    arc.classList.toggle("is-skip", tick.quarantined);
    $("capturePct").textContent = `${Math.round(tick.progress_pct)}%`;
    $("captureStatus").textContent = tick.status_text;
    $("magicBarkSkipped").textContent = `${tick.bark_count}`;
    $("magicKnowledgePct").textContent = `${Math.round(tick.room_knowledge_pct)}%`;

    if (tick.done) {
      svg.classList.remove("is-scanning");
      arc.classList.remove("is-skip");
      try {
        const data = await scanPromise;
        applyScanData(data);
      } catch (err) {
        $("captureStatus").textContent = "Scan failed — try again";
        console.error(err);
      }
      btn.disabled = false;
      btn.textContent = "✨ 15-Second Velvet Scan";
    }
  };

  ws.onerror = async () => {
    svg.classList.remove("is-scanning");
    try {
      const data = await scanPromise;
      applyScanData(data);
      $("capturePct").textContent = "100%";
      $("captureStatus").textContent = "Room captured cleanly!";
    } catch (err) {
      console.error(err);
    }
    btn.disabled = false;
    btn.textContent = "✨ 15-Second Velvet Scan";
  };
}

function applyScanData(data) {
  state.scan = data;
  updateProvenanceBanner(data);
  if (data.verified_score_after) {
    state.compareMode = "verified";
    if ($("btnCompareBefore")) $("btnCompareBefore").classList.remove("is-active");
    if ($("btnCompareAfter")) $("btnCompareAfter").classList.remove("is-active");
    if ($("btnCompareVerified")) {
      $("btnCompareVerified").hidden = false;
      $("btnCompareVerified").disabled = false;
      $("btnCompareVerified").classList.add("is-active");
    }
  }
  renderSoundScore();
  renderProLab(data);
  if (data.action_plan) {
    renderActionPlan(data.action_plan);
    if (Array.isArray(data.action_plan.ghost_move) && data.action_plan.ghost_move.length === 2) {
      state.ghostSpeaker = { x: data.action_plan.ghost_move[0], y: data.action_plan.ghost_move[1] };
      if (state.dollhouse) {
        state.dollhouse.setState({ ghostSpeaker: state.ghostSpeaker });
      }
    }
  }
  if (document.getElementById("view-pro").classList.contains("is-active")) {
    loadExportPreview(state.activeExportFormat);
  }
}

function setJourneyStep(doneCount) {
  const steps = [$("guideStep1"), $("guideStep2"), $("guideStep3")];
  steps.forEach((el, idx) => {
    if (!el) return;
    el.classList.remove("is-done", "is-current");
    if (idx < doneCount) el.classList.add("is-done");
    else if (idx === doneCount) el.classList.add("is-current");
  });
}

function renderActionPlan(plan) {
  const list = $("actionPlanList");
  const badge = $("signalQualityBadge");
  if (!list || !plan) return;
  if (badge) {
    badge.classList.remove("is-good", "is-warn", "is-bad");
    if (plan.signal_quality === "good") {
      badge.classList.add("is-good");
      badge.textContent = "Good level";
    } else if (plan.signal_quality === "clipped") {
      badge.classList.add("is-bad");
      badge.textContent = "Too loud — lower volume slightly";
    } else {
      badge.classList.add("is-warn");
      badge.textContent = "Too quiet — turn speakers up slightly";
    }
  }
  list.innerHTML = "";
  (plan.actions || []).forEach((item) => {
    const card = document.createElement("div");
    card.className = "action-item";

    const top = document.createElement("div");
    top.className = "action-item-top";
    const imp = document.createElement("span");
    imp.className = "action-badge";
    imp.textContent = item.impact_label;
    top.appendChild(imp);

    const title = document.createElement("h3");
    title.className = "action-title";
    title.textContent = item.title;

    const detail = document.createElement("p");
    detail.className = "action-detail";
    detail.textContent = item.detail;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = item.cta_action === "apply_pipewire"
      ? "btn-primary btn-sm action-cta"
      : "btn-ghost btn-sm action-cta";
    if (item.cta_action === "apply_pipewire" && state.pwLiveActive) {
      btn.textContent = "✅ Live on Speakers (Tap to Turn Off)";
      btn.addEventListener("click", bypassPipeWire);
    } else {
      btn.textContent = item.cta_label;
      btn.addEventListener("click", () => handleActionCta(item.cta_action, plan));
    }

    card.appendChild(top);
    card.appendChild(title);
    card.appendChild(detail);
    card.appendChild(btn);
    list.appendChild(card);
  });
}

function handleActionCta(action, plan) {
  if (action === "enter_room_dims") {
    const tab = $("tab-guided");
    if (tab) tab.click();
    setTimeout(() => {
      const lx = $("roomLx");
      if (lx) {
        lx.scrollIntoView({ behavior: "smooth", block: "center" });
        lx.focus();
      }
    }, 100);
  } else if (action === "show_3d") {
    if (plan && Array.isArray(plan.ghost_move) && plan.ghost_move.length === 2) {
      state.ghostSpeaker = { x: plan.ghost_move[0], y: plan.ghost_move[1] };
    }
    const tab = $("tab-guided");
    if (tab) tab.click();
    setTimeout(refreshModalHeatmap, 80);
  } else if (action === "open_treatment") {
    const tab = $("tab-guided");
    if (tab) tab.click();
    setTimeout(() => {
      const target = $("treatFreq");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 120);
  } else if (action === "apply_pipewire") {
    applyPipeWire();
  }
}

async function fetchRoomProfile() {
  try {
    const res = await fetch("/api/room");
    if (!res.ok) return;
    const room = await res.json();
    applyRoomProfileUI(room);
  } catch (_) {}
}

function applyRoomProfileUI(room) {
  state.room = room;
  if ($("roomLx")) $("roomLx").value = String(room.lx);
  if ($("roomLy")) $("roomLy").value = String(room.ly);
  if ($("roomLz")) $("roomLz").value = String(room.lz);
  if ($("spkX") && room.speaker) $("spkX").value = String(room.speaker[0]);
  if ($("spkY") && room.speaker) $("spkY").value = String(room.speaker[1]);
  if ($("micX") && room.mic) $("micX").value = String(room.mic[0]);
  if ($("micY") && room.mic) $("micY").value = String(room.mic[1]);
  document.querySelectorAll(".spk-chip").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.spk === room.speaker_type);
  });
  const statusEl = $("roomDimsStatus");
  if (statusEl) {
    statusEl.textContent = room.geometry_measured
      ? `Measured room: ${room.lx} × ${room.ly} × ${room.lz} m`
      : "Room size: Not measured yet (optional)";
  }
}

async function selectSpeakerType(speakerType) {
  try {
    const room = await postJson("/api/room", { speaker_type: speakerType });
    applyRoomProfileUI(room);
    if ($("browserMicNote")) {
      const labels = {
        laptop: "Laptop speakers selected — deep bass below 260 Hz is protected.",
        bookshelf: "Bookshelf / Hi-Fi selected — subwoofer tips hidden.",
        floorstanding: "Floorstanding selected — full bass range enabled.",
        subwoofer: "Subwoofer system selected — sub blend tips enabled.",
      };
      $("browserMicNote").textContent = labels[speakerType] || "";
    }
  } catch (err) {
    console.warn("Speaker type update failed", err);
  }
}

async function saveCustomRoomDims() {
  try {
    const lx = parseFloat($("roomLx").value || "4.8");
    const ly = parseFloat($("roomLy").value || "6.0");
    const lz = parseFloat($("roomLz").value || "2.7");
    const spkX = parseFloat($("spkX") ? $("spkX").value : "1.15");
    const spkY = parseFloat($("spkY") ? $("spkY").value : "1.14");
    const micX = parseFloat($("micX") ? $("micX").value : "3.22");
    const micY = parseFloat($("micY") ? $("micY").value : "2.04");
    const room = await postJson("/api/room", {
      preset_name: "custom",
      lx,
      ly,
      lz,
      speaker: [spkX, spkY, 1.05],
      mic: [micX, micY, 1.05],
      geometry_measured: true,
    });
    applyRoomProfileUI(room);
    scheduleHeatmapRefresh();
  } catch (_) {
    scheduleHeatmapRefresh();
  }
}

async function runQuickScanSilently() {
  try {
    const injectBark = $("toggleDogBark").checked;
    const injectRattle = $("proInjectRattle").checked;
    const driftPpm = parseFloat($("proDriftPpm").value || "47");
    const data = await postJson("/api/virtual/scan", {
      inject_bark: injectBark,
      drift_ppm: driftPpm,
      inject_rattle: injectRattle,
    });
    applyScanData(data);
    $("capturePct").textContent = "100%";
    $("captureRingArc").style.strokeDashoffset = "0";
    $("captureStatus").textContent = "Room ready to tune";
  } catch (err) {
    console.error("Initial scan failed", err);
  }
}

// ---------------------------------------------------------------------------
// Preference BO Taste Wizard
// ---------------------------------------------------------------------------
function describeTasteShort(params) {
  const bass = params.bass_db >= 4 ? "Deeper bass" : params.bass_db <= 1.5 ? "Lighter bass" : "Balanced bass";
  const top = params.tilt_db_oct <= -1.0 ? "soft highs" : params.tilt_db_oct >= -0.45 ? "bright highs" : "smooth highs";
  return `${bass} · ${top}`;
}

async function fetchNextPreference(outcome = null) {
  if (outcome && state.currentPair) {
    state.preferenceChoices.push({
      a: state.currentPair.a,
      b: state.currentPair.b,
      outcome,
    });
  }
  try {
    const resp = await postJson("/api/preference/next", {
      choices: state.preferenceChoices,
    });
    state.currentPair = resp.pair;
    $("tasteFlavorLabel").textContent = resp.flavor_label;
    $("tasteFlavorDesc").textContent = resp.flavor_description;
    $("tasteStepBadge").textContent = `${resp.n_choices} ${resp.n_choices === 1 ? "pick" : "picks"}`;
    $("tasteAMeta").textContent = describeTasteShort(resp.pair.a);
    $("tasteBMeta").textContent = describeTasteShort(resp.pair.b);
    if (resp.updated_scan) {
      applyScanData(resp.updated_scan);
      if (outcome) {
        $("browserMicNote").textContent = "Updated your sound profile to match your taste!";
        state.hasCompared = true;
        if (state.hasMeasured && !state.pwLiveActive) setJourneyStep(2);
      }
    }
  } catch (err) {
    console.error("Preference next failed", err);
  }
}

// ---------------------------------------------------------------------------
// Guided Tune: 24x24 Bass Modal Heatmap
// ---------------------------------------------------------------------------
function dbToHeatmapColor(t) {
  // Smooth acoustic inferno-teal ramp in [0, 1]
  const stops = [
    [0.0, [20, 32, 82]],
    [0.33, [15, 118, 110]],
    [0.65, [245, 166, 35]],
    [1.0, [239, 68, 68]],
  ];
  const x = Math.max(0, Math.min(1, t));
  let i = 0;
  while (i < stops.length - 2 && x > stops[i + 1][0]) i++;
  const [t0, c0] = stops[i];
  const [t1, c1] = stops[i + 1];
  const u = (x - t0) / (t1 - t0);
  const r = Math.round(c0[0] + (c1[0] - c0[0]) * u);
  const g = Math.round(c0[1] + (c1[1] - c0[1]) * u);
  const b = Math.round(c0[2] + (c1[2] - c0[2]) * u);
  return `rgb(${r},${g},${b})`;
}

let heatmapTimer = null;
function scheduleHeatmapRefresh() {
  clearTimeout(heatmapTimer);
  heatmapTimer = setTimeout(refreshModalHeatmap, 45);
}

async function refreshModalHeatmap() {
  const freqHz = parseFloat($("modalFreqSlider").value);
  const lx = parseFloat($("roomLx").value || "4.8");
  const ly = parseFloat($("roomLy").value || "6.0");
  const lz = parseFloat($("roomLz").value || "2.7");
  $("modalFreqReadout").textContent = Math.round(freqHz);

  try {
    const data = await postJson("/api/modal-heatmap", {
      freq_hz: freqHz,
      lx,
      ly,
      lz,
      spk_x: state.scan ? state.scan.room.speaker[0] : 1.14,
      spk_y: state.scan ? state.scan.room.speaker[1] : 1.15,
    });
    drawModalHeatmap(data);
  } catch (err) {
    console.error("Heatmap error", err);
  }
}

function drawModalHeatmap(data) {
  if (!state.dollhouse && $("dollhouse3dCanvas")) {
    state.dollhouse = new RoomDollhouse3D($("dollhouse3dCanvas"));
  }
  if (state.dollhouse) {
    state.dollhouse.setState({
      heatmap: data,
      micPos: state.scan ? state.scan.room.mic : [data.lx * 0.67, data.ly * 0.34, 1.05],
      ghostSpeaker: state.ghostSpeaker,
      reflections: state.scan ? state.scan.early_reflections : [],
    });
  }
  const canvas = $("modalHeatmapCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const ny = data.ny;
  const nx = data.nx;
  const cellW = W / nx;
  const cellH = H / ny;
  const span = Math.max(1e-6, data.max_db - data.min_db);

  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const val = data.grid[iy][ix];
      const norm = (val - data.min_db) / span;
      ctx.fillStyle = dbToHeatmapColor(norm);
      ctx.fillRect(ix * cellW, iy * cellH, cellW + 0.8, cellH + 0.8);
    }
  }

  // Subtle room border + grid
  ctx.strokeStyle = "rgba(255,255,255,0.14)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath();
    ctx.moveTo((W * i) / 4, 0);
    ctx.lineTo((W * i) / 4, H);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, (H * i) / 4);
    ctx.lineTo(W, (H * i) / 4);
    ctx.stroke();
  }

  // Speaker icon
  const sx = (data.spk_x / data.lx) * W;
  const sy = (data.spk_y / data.ly) * H;
  ctx.fillStyle = "#0b0e13";
  ctx.strokeStyle = "#f5a623";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(sx, sy, 13, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "#f5a623";
  ctx.font = "bold 12px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("S", sx, sy);

  // Listening seat icon
  const micX = state.scan ? state.scan.room.mic[0] : data.lx * 0.67;
  const micY = state.scan ? state.scan.room.mic[1] : data.ly * 0.34;
  const mx = (micX / data.lx) * W;
  const my = (micY / data.ly) * H;
  ctx.fillStyle = "#0b0e13";
  ctx.strokeStyle = "#2dd4bf";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(mx, my, 15, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "#2dd4bf";
  ctx.fillText("👂", mx, my + 1);

  // Corner labels
  ctx.fillStyle = "rgba(255,255,255,0.85)";
  ctx.font = "11px monospace";
  ctx.textAlign = "left";
  ctx.fillText(`${data.lx.toFixed(1)}m × ${data.ly.toFixed(1)}m · f_S = ${data.schroeder_hz.toFixed(0)} Hz`, 12, 18);

  // Nearest modes pills
  const list = $("nearestModesList");
  list.innerHTML = data.nearest_modes
    .map(
      (m) => `<span class="mode-chip">(${m.nx},${m.ny},${m.nz}) ${m.freq_hz.toFixed(1)} Hz</span>`
    )
    .join("");
}

// ---------------------------------------------------------------------------
// Guided Tune: 4-Move Placement Coach
// ---------------------------------------------------------------------------
async function proposePlacementMove() {
  const btn = $("btnPlacementStep");
  btn.disabled = true;
  try {
    const resp = await postJson("/api/placement/step", {
      history: state.placementHistory,
      lx: parseFloat($("roomLx").value || "4.8"),
      ly: parseFloat($("roomLy").value || "6.0"),
      lz: parseFloat($("roomLz").value || "2.7"),
      preset: "hybrid",
    });

    state.placementHistory.push({ x: resp.next_x, y: resp.next_y, cost: resp.predicted_cost });
    $("placementStepNum").textContent = `Step ${Math.min(resp.step_number, 4)} / 4`;
    $("placementDirection").textContent = resp.direction_label;
    $("placementCoord").textContent = `Target: (${resp.next_x.toFixed(2)} m, ${resp.next_y.toFixed(2)} m)`;
    $("placementDetail").textContent = `${resp.move_instruction} EI: ${resp.expected_improvement.toFixed(2)}`;
    updateMagicArrow(resp.delta_x_cm, resp.delta_y_cm);
    state.ghostSpeaker = { x: resp.next_x, y: resp.next_y };
    if (state.dollhouse) {
      state.dollhouse.setState({ ghostSpeaker: state.ghostSpeaker });
    }

    const ul = $("placementHistory");
    const li = document.createElement("li");
    li.textContent = `#${resp.step_number}: (${resp.next_x.toFixed(2)}m, ${resp.next_y.toFixed(2)}m) · Δ(${resp.delta_x_cm >= 0 ? "+" : ""}${resp.delta_x_cm.toFixed(0)}, ${resp.delta_y_cm >= 0 ? "+" : ""}${resp.delta_y_cm.toFixed(0)}) cm · J=${resp.predicted_cost.toFixed(2)}`;
    ul.prepend(li);
  } catch (err) {
    console.error("Placement step error", err);
  }
  btn.disabled = false;
}

function resetPlacement() {
  state.placementHistory = [];
  $("placementStepNum").textContent = "Step 0 / 4";
  $("placementDirection").textContent = "Ready to propose move #1";
  $("placementCoord").textContent = "Current: (1.14 m, 1.15 m)";
  $("placementDetail").textContent = "Expected improvement: —";
  $("placementHistory").innerHTML = "";
}

// ---------------------------------------------------------------------------
// Guided Tune: Pareto Preference Scrubber
// ---------------------------------------------------------------------------
async function fetchPareto() {
  const btn = $("btnParetoCompute");
  btn.disabled = true;
  btn.textContent = "Solving...";
  try {
    const body = state.scan
      ? {
          freqs_hz: state.scan.freqs_hz,
          mag_db: state.scan.mag_db,
          target_db: state.scan.target_db,
        }
      : {};
    const data = await postJson("/api/drc/pareto", body);
    state.pareto = data;
    const slider = $("paretoSlider");
    slider.min = "0";
    slider.max = String(data.points.length - 1);
    slider.value = String(data.knee_index);
    renderParetoPoint(data.knee_index);
  } catch (err) {
    console.error("Pareto failed", err);
  }
  btn.disabled = false;
  btn.textContent = "Recompute";
}

function renderParetoPoint(idx) {
  if (!state.pareto || !state.pareto.points.length) return;
  const pt = state.pareto.points[Math.max(0, Math.min(state.pareto.points.length - 1, idx))];
  const badge = $("paretoKneeBadge");
  badge.textContent = pt.label;
  badge.classList.toggle("is-knee", pt.is_knee);
  $("paretoBoostReadout").textContent = `Boost cap: ${pt.max_boost_db.toFixed(1)} dB`;
  $("paretoErr").textContent = pt.minimax_err.toFixed(3);
  $("paretoHeadroom").textContent = `${pt.headroom_loss_db.toFixed(2)} dB`;
  $("paretoPreRing").textContent = `${pt.max_pre_ring_db.toFixed(1)} dB`;
  $("paretoPunch").textContent = `${pt.transient_crest_delta_db >= 0 ? "+" : ""}${pt.transient_crest_delta_db.toFixed(2)} dB`;

  $("paretoDots").innerHTML = state.pareto.points
    .map(
      (p) => `<div class="pareto-dot ${p.is_knee ? "is-knee" : ""} ${p.index === pt.index ? "is-selected" : ""}"></div>`
    )
    .join("");
}

// ---------------------------------------------------------------------------
// Guided Tune: DIY Room Treatment Generator
// ---------------------------------------------------------------------------
async function fetchTreatmentPlan() {
  const freqHz = parseFloat($("treatFreq").value || "68");
  const thicknessCm = parseFloat($("treatThickness").value || "10");
  const prime = parseInt($("treatPrime").value || "7", 10);
  try {
    const plan = await postJson("/api/treatment/plan", {
      freq_hz: freqHz,
      thickness_cm: thicknessCm,
      prime,
    });
    state.treatmentPlan = plan;
    $("mikiStat").textContent = `α @ ${plan.freq_hz.toFixed(0)} Hz = ${plan.miki_alpha_at_target.toFixed(2)}`;
    $("helmholtzKv").innerHTML =
      `Slot: ${plan.helmholtz_slat.slot_width_mm} mm<br>` +
      `Slat: ${plan.helmholtz_slat.slat_width_mm} mm<br>` +
      `Cavity: ${plan.helmholtz_slat.cavity_depth_cm} cm<br>` +
      `Tuned: ${plan.helmholtz_slat.tuned_hz} Hz`;
    $("mlvKv").innerHTML =
      `Mass: ${plan.mlv_membrane.mass_kg_m2} kg/m²<br>` +
      `Cavity: ${plan.mlv_membrane.cavity_depth_cm} cm<br>` +
      `Tuned: ${plan.mlv_membrane.tuned_hz} Hz`;
    const q = plan.qrd;
    const cm = plan.coiled_metamaterial;
    $("qrdKv").innerHTML =
      `QRD N=${q.prime_n} (${Math.round(q.f_low_hz)}–${Math.round(q.f_high_hz)} Hz)<br>` +
      `Max depth: ${(q.max_depth_m * 100).toFixed(1)} cm<br>` +
      `Coiled L: ${(cm.effective_length_m * 100).toFixed(0)} cm<br>` +
      `Tile depth: ${(cm.outer_thickness_m * 100).toFixed(1)} cm`;
    drawMikiCurve(plan.miki_freqs_hz, plan.miki_alpha);
  } catch (err) {
    console.error("Treatment plan failed", err);
  }
}

function drawMikiCurve(freqs, alphas) {
  const canvas = $("mikiCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = 16;
  const logMin = Math.log10(freqs[0]);
  const logMax = Math.log10(freqs[freqs.length - 1]);

  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1.0].forEach((yVal) => {
    const y = H - pad - yVal * (H - 2 * pad);
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(W - pad, y);
    ctx.stroke();
  });

  ctx.strokeStyle = "#2dd4bf";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  freqs.forEach((f, i) => {
    const x = pad + ((Math.log10(f) - logMin) / (logMax - logMin)) * (W - 2 * pad);
    const y = H - pad - Math.max(0, Math.min(1, alphas[i])) * (H - 2 * pad);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

// ---------------------------------------------------------------------------
// Pro Lab: Frequency Response Canvas + Telemetry + Exports
// ---------------------------------------------------------------------------
function renderProLab(data) {
  $("proDriftOut").textContent =
    data.drift_ppm != null ? `${data.drift_ppm.toFixed(2)} ppm` : "Not measured (needs sweep)";
  $("proKnowledgeOut").textContent =
    data.room_knowledge_pct != null ? `${data.room_knowledge_pct.toFixed(1)}%` : "Not measured";
  $("proBarkOut").textContent = `${data.bark_quarantined_frames} / ${data.total_frames}`;
  $("proPreampOut").textContent = `${data.preamp_db.toFixed(1)} dB (${data.headroom_loss_db.toFixed(1)})`;
  $("proSchroederOut").textContent =
    data.is_simulated || (state.room && state.room.geometry_measured)
      ? `${data.room.schroeder_hz.toFixed(0)} Hz (model)`
      : "Needs real room dims";
  $("proGradeClarityOut").textContent =
    data.grade != null
      ? `${data.grade.c50_db.toFixed(1)} / ${data.grade.c80_db.toFixed(1)} dB`
      : "Not measured (needs sweep)";

  const rattleBox = $("proRattleBox");
  if (data.bsr_rattle == null) {
    rattleBox.classList.add("is-clean");
    $("proRattleTitle").textContent = "BSR Rattle Check: Not measured yet";
    $("proRattleBody").textContent = "Run a Laptop Mic Sweep to test for speaker or room rattles.";
  } else {
    rattleBox.classList.toggle("is-clean", !data.bsr_rattle.detected);
    $("proRattleTitle").textContent = data.bsr_rattle.detected
      ? `BSR Alert: ${data.bsr_rattle.source_type || "Detected"}`
      : "BSR Rattle Check: Clean";
    $("proRattleBody").textContent = data.bsr_rattle.explanation;
  }

  $("sbirTableBody").innerHTML = data.sbir_notches.length
    ? data.sbir_notches
        .map(
          (n) =>
            `<tr><td>${n.wall}</td><td>${n.path_diff_m.toFixed(2)}</td><td>${n.delay_ms.toFixed(2)}</td><td>${
              isFinite(n.f_null_hz) ? n.f_null_hz.toFixed(0) : "—"
            }</td></tr>`
        )
        .join("")
    : `<tr><td colspan="4">Not measured — enter real room &amp; speaker distances in Guided Tune.</td></tr>`;

  $("reflectionsTableBody").innerHTML = data.early_reflections.length
    ? data.early_reflections
        .map(
          (r) =>
            `<tr><td>${r.wall || "multi"}</td><td>${r.order}</td><td>${r.delay_ms.toFixed(2)}</td><td>${r.level_db_rel.toFixed(1)}</td></tr>`
        )
        .join("")
    : `<tr><td colspan="4">Not measured — enter real room &amp; speaker distances in Guided Tune.</td></tr>`;

  drawFrPlot(data);
}

function drawFrPlot(data) {
  const canvas = $("frPlotCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!data || !data.freqs_hz || !data.freqs_hz.length) {
    ctx.fillStyle = "rgba(154,164,178,0.85)";
    ctx.font = "15px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No real measurement yet — run Phone Mic or Laptop Sweep.", W / 2, H / 2);
    return;
  }

  const padL = 48;
  const padR = 20;
  const padT = 18;
  const padB = 34;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const fMin = 20;
  const fMax = 18000;
  const logMin = Math.log10(fMin);
  const logMax = Math.log10(fMax);
  const dbMin = -20;
  const dbMax = 16;

  const fx = (f) => padL + ((Math.log10(Math.max(fMin, Math.min(fMax, f))) - logMin) / (logMax - logMin)) * pw;
  const dy = (db) => padT + ((dbMax - Math.max(dbMin, Math.min(dbMax, db))) / (dbMax - dbMin)) * ph;

  // Background grid
  ctx.strokeStyle = "rgba(255,255,255,0.07)";
  ctx.lineWidth = 1;
  ctx.font = "11px monospace";
  ctx.fillStyle = "rgba(154,164,178,0.85)";
  ctx.textAlign = "center";

  [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].forEach((f) => {
    const x = fx(f);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, H - padB);
    ctx.stroke();
    ctx.fillText(f >= 1000 ? `${f / 1000}k` : `${f}`, x, H - 12);
  });

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  [-15, -10, -5, 0, 5, 10, 15].forEach((db) => {
    const y = dy(db);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(`${db > 0 ? "+" : ""}${db}`, padL - 8, y);
  });

  // NMP Null-Protected shading bands (only when actually measured/present)
  if (Array.isArray(data.nmp_mask) && data.nmp_mask.length === data.freqs_hz.length) {
    ctx.fillStyle = "rgba(248, 113, 113, 0.22)";
    for (let i = 0; i < data.freqs_hz.length - 1; i++) {
      if (data.nmp_mask[i] < 0.72) {
        const x0 = fx(data.freqs_hz[i]);
        const x1 = fx(data.freqs_hz[i + 1]);
        ctx.fillRect(x0, padT, Math.max(2, x1 - x0), ph);
      }
    }
  }

  const drawLine = (vals, color, width, dash = []) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    data.freqs_hz.forEach((f, i) => {
      const x = fx(f);
      const y = dy(vals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawLine(data.mag_db, "#64748b", 2.0);
  drawLine(data.target_db, "#f5a623", 1.8, [6, 5]);
  drawLine(data.corrected_db, "#2dd4bf", 2.4, [3, 3]);
  if (Array.isArray(data.verified_mag_db) && data.verified_mag_db.length === data.freqs_hz.length) {
    drawLine(data.verified_mag_db, "#4ade80", 2.8);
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
// Wire up events & boot
// ---------------------------------------------------------------------------
function initEvents() {
  $("btnVelvetScan").addEventListener("click", runLiveVelvetScan);
  $("btnCompareBefore").addEventListener("click", () => {
    state.compareMode = "before";
    $("btnCompareBefore").classList.add("is-active");
    $("btnCompareAfter").classList.remove("is-active");
    if ($("btnCompareVerified")) $("btnCompareVerified").classList.remove("is-active");
    renderSoundScore();
    if (state.audioEl && !state.audioEl.paused) playActiveStem();
  });
  $("btnCompareAfter").addEventListener("click", () => {
    state.compareMode = "after";
    $("btnCompareAfter").classList.add("is-active");
    $("btnCompareBefore").classList.remove("is-active");
    if ($("btnCompareVerified")) $("btnCompareVerified").classList.remove("is-active");
    renderSoundScore();
    if (state.audioEl && !state.audioEl.paused) playActiveStem();
  });
  if ($("btnCompareVerified")) {
    $("btnCompareVerified").addEventListener("click", () => {
      if (!state.scan || !state.scan.verified_score_after) return;
      state.compareMode = "verified";
      $("btnCompareVerified").classList.add("is-active");
      $("btnCompareBefore").classList.remove("is-active");
      $("btnCompareAfter").classList.remove("is-active");
      renderSoundScore();
    });
  }

  $("btnTasteA").addEventListener("click", () => fetchNextPreference("a"));
  $("btnTasteTie").addEventListener("click", () => fetchNextPreference("tie"));
  $("btnTasteB").addEventListener("click", () => fetchNextPreference("b"));
  $("btnListenTasteA").addEventListener("click", () => playTasteVariant("taste_a"));
  $("btnListenTasteB").addEventListener("click", () => playTasteVariant("taste_b"));

  document.querySelectorAll("#stemPicker .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeStem = btn.dataset.stem;
      document.querySelectorAll("#stemPicker .chip-btn").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.stem === state.activeStem);
      });
      if (state.audioEl && !state.audioEl.paused) playActiveStem();
    });
  });
  $("btnStemPlay").addEventListener("click", playActiveStem);
  $("btnStemStop").addEventListener("click", stopStemAudio);

  $("btnBrowserMic").addEventListener("click", () => recordBrowserMic(false));
  if ($("btnLaptopSweep")) $("btnLaptopSweep").addEventListener("click", () => runLaptopSweep(false));
  if ($("btnVerifyAfter")) $("btnVerifyAfter").addEventListener("click", runVerifyAfter);
  $("btnMusicTune").addEventListener("click", runMusicTune);

  document.querySelectorAll(".spk-chip").forEach((btn) => {
    btn.addEventListener("click", () => selectSpeakerType(btn.dataset.spk));
  });
  if ($("btnSaveRealRoom")) {
    $("btnSaveRealRoom").addEventListener("click", saveCustomRoomDims);
  }

  $("btnPwApply").addEventListener("click", applyPipeWire);
  $("btnPwBypass").addEventListener("click", bypassPipeWire);
  if ($("btnDollhouseReset")) {
    $("btnDollhouseReset").addEventListener("click", () => {
      if (state.dollhouse) state.dollhouse.resetView();
    });
  }

  $("btnMagicDownload").addEventListener("click", async () => {
    const fmt = $("magicExportSelect").value;
    try {
      const resp = await postJson("/api/export", { format: fmt });
      downloadText(resp.filename, resp.content);
      $("magicExportFeedback").textContent = `Downloaded ${resp.filename}`;
    } catch (err) {
      $("magicExportFeedback").textContent = "Could not download right now.";
    }
  });

  $("modalFreqSlider").addEventListener("input", scheduleHeatmapRefresh);
  ["roomLx", "roomLy", "roomLz"].forEach((id) => {
    $(id).addEventListener("change", saveCustomRoomDims);
  });

  $("btnPlacementStep").addEventListener("click", proposePlacementMove);
  $("btnPlacementReset").addEventListener("click", resetPlacement);

  $("btnParetoCompute").addEventListener("click", fetchPareto);
  $("paretoSlider").addEventListener("input", (e) => {
    renderParetoPoint(parseInt(e.target.value, 10));
  });

  $("btnComputeTreatment").addEventListener("click", fetchTreatmentPlan);
  $("btnDownloadStl").addEventListener("click", () => {
    if (state.treatmentPlan) {
      downloadText(`openschroeder_qrd_n${state.treatmentPlan.qrd.prime_n}.stl`, state.treatmentPlan.qrd_stl);
    }
  });
  $("btnDownloadScad").addEventListener("click", () => {
    if (state.treatmentPlan) {
      downloadText(`openschroeder_qrd_n${state.treatmentPlan.qrd.prime_n}.scad`, state.treatmentPlan.qrd_openscad);
    }
  });
  $("btnDownloadCoiled").addEventListener("click", () => {
    if (state.treatmentPlan) {
      downloadText(`openschroeder_coiled_${Math.round(state.treatmentPlan.freq_hz)}hz.scad`, state.treatmentPlan.coiled_openscad);
    }
  });

  $("btnProRescan").addEventListener("click", runQuickScanSilently);

  document.querySelectorAll("#exportFormatTabs .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadExportPreview(btn.dataset.fmt));
  });
  $("btnExportDownload").addEventListener("click", () => {
    if (state.activeExportArtifact) {
      downloadText(state.activeExportArtifact.filename, state.activeExportArtifact.content);
    }
  });
  $("btnExportCopy").addEventListener("click", async () => {
    if (state.activeExportArtifact && navigator.clipboard) {
      await navigator.clipboard.writeText(state.activeExportArtifact.content);
      $("btnExportCopy").textContent = "Copied!";
      setTimeout(() => ($("btnExportCopy").textContent = "Copy"), 1200);
    }
  });
}

// ---------------------------------------------------------------------------
// Sprint 1: Musical Audition Player, Browser Mic, Music Tune & PipeWire Apply
// ---------------------------------------------------------------------------
function ensureAudioEl() {
  if (!state.audioEl) {
    state.audioEl = new Audio();
    state.audioEl.loop = true;
    state.audioEl.crossOrigin = "anonymous";
  }
  return state.audioEl;
}

function playActiveStem() {
  const el = ensureAudioEl();
  const variant = state.compareMode === "after" ? "after" : "before";
  el.src = `/api/audio/stem/${encodeURIComponent(state.activeStem)}?variant=${variant}&t=${Date.now()}`;
  $("stemStatus").textContent = variant === "after" ? "Playing After" : "Playing Before";
  el.play().catch((err) => {
    $("stemStatus").textContent = "Tap play to start audio";
    console.warn("Audio play blocked:", err);
  });
}

function playTasteVariant(variant) {
  const el = ensureAudioEl();
  const params = state.currentPair
    ? variant === "taste_a"
      ? state.currentPair.a
      : state.currentPair.b
    : { bass_db: 3.5, tilt_db_oct: -0.8, voice_db: 0.0 };
  const q = new URLSearchParams({
    variant,
    bass_db: String(params.bass_db),
    tilt_db_oct: String(params.tilt_db_oct),
    voice_db: String(params.voice_db),
    t: String(Date.now()),
  });
  el.loop = false;
  el.src = `/api/audio/stem/walking_bass?${q.toString()}`;
  $("stemStatus").textContent = variant === "taste_a" ? "Playing Option A" : "Playing Option B";
  el.play().catch(() => {});
}

function stopStemAudio() {
  if (state.audioEl) {
    state.audioEl.pause();
    state.audioEl.currentTime = 0;
  }
  $("stemStatus").textContent = "Stopped";
}

async function recordBrowserMic(isVerification = false) {
  const note = $("browserMicNote");
  const btn = $("btnBrowserMic");
  const meterFill = $("micLevelFill");
  const meterLabel = $("micLevelLabel");
  const autoProbe = $("toggleAutoProbe") ? $("toggleAutoProbe").checked : true;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    note.textContent = "Mic access needs HTTPS or localhost.";
    return;
  }
  btn.disabled = true;
  note.textContent = isVerification
    ? "Verifying live filter — requesting mic..."
    : "Requesting mic access...";

  let sr = 48000;
  let merged = null;
  let voiceDspDisabled = false;
  let probeStarted = false;

  // Phase 1: Acquire mic, optionally play soft rushing sound from laptop, capture 4.5 s
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    const track = stream.getAudioTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    voiceDspDisabled =
      settings.echoCancellation === false ||
      settings.noiseSuppression === false ||
      settings.autoGainControl === false;

    if (autoProbe) {
      note.textContent = "Starting soft sound from laptop speakers...";
      try {
        await postJson("/api/live/probe/start", {
          duration_s: 6.5,
          rms: 0.08,
          keep_filter_active: Boolean(isVerification),
        });
        probeStarted = true;
        await new Promise((r) => setTimeout(r, 400));
      } catch (err) {
        console.warn("Auto probe unavailable, continuing mic-only:", err);
      }
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    const chunks = [];
    let total = 0;
    const targetSamples = Math.round(ctx.sampleRate * 4.5);

    note.textContent = "Slowly wave this phone in a small circle around your head!";
    $("captureStatus").textContent = isVerification
      ? "Measuring with filter ON..."
      : "Listening from this device...";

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
        const rms = Math.sqrt(sumSq / Math.max(1, ch.length));
        const rmsDb = 20 * Math.log10(Math.max(rms, 1e-5));
        const meterPct = Math.max(2, Math.min(100, Math.round(((rmsDb + 60) / 58) * 100)));
        if (meterFill) {
          meterFill.style.width = `${meterPct}%`;
          meterFill.classList.toggle("is-quiet", rmsDb < -48);
          meterFill.classList.toggle("is-hot", peak > 0.92);
        }
        if (meterLabel) {
          meterLabel.textContent = peak > 0.92 ? "Too loud" : rmsDb < -48 ? "Too quiet" : "Great level";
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
    sr = ctx.sampleRate;
    await ctx.close();

    merged = new Float32Array(total);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.length;
    }
  } catch (err) {
    const name = err && err.name ? err.name : "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      note.textContent = "Microphone permission was denied — allow mic access in your browser settings.";
    } else if (name === "NotFoundError") {
      note.textContent = "No microphone was found on this device.";
    } else {
      note.textContent = `Could not start microphone: ${name || (err && err.message) || "unknown error"}`;
    }
    console.warn(err);
    if (probeStarted) {
      postJson("/api/live/probe/stop", {}).catch(() => {});
    }
    if (meterFill) meterFill.style.width = "0%";
    if (meterLabel) meterLabel.textContent = "Mic idle";
    btn.disabled = false;
    return;
  } finally {
    if (probeStarted) {
      postJson("/api/live/probe/stop", {}).catch(() => {});
    }
  }

  // Phase 2: Upload and analyze captured audio
  try {
    note.textContent = isVerification
      ? "Comparing verified live measurement..."
      : "Analyzing your real room recording...";
    const compact = new Array(merged.length);
    for (let i = 0; i < merged.length; i++) {
      compact[i] = Math.round(merged[i] * 1e5) / 1e5;
    }

    const resp = await postJson("/api/live/analyze-pcm", {
      sample_rate: sr,
      mode: "mmm",
      pcm_mic: compact,
      voice_dsp_disabled: voiceDspDisabled,
      is_verification: Boolean(isVerification),
    });
    if (resp.scan) {
      applyScanData(resp.scan);
    }

    state.hasMeasured = true;
    setJourneyStep(isVerification || state.pwLiveActive ? 3 : 1);
    $("captureStatus").textContent = isVerification
      ? "Live filter verified!"
      : "Room measured! Check your plan below.";
    note.textContent = resp.warnings.length
      ? resp.warnings[0]
      : `Heard ${resp.frames_kept} clean frames (${resp.frames_quarantined} skipped).`;
  } catch (err) {
    note.textContent = `Recorded audio, but analysis failed: ${err && err.message ? err.message : "unknown error"}`;
    console.warn(err);
  } finally {
    if (meterFill) meterFill.style.width = "0%";
    if (meterLabel) meterLabel.textContent = "Done";
    btn.disabled = false;
  }
}

async function runLaptopSweep(keepFilterActive = false) {
  const btn = $("btnLaptopSweep");
  const note = $("browserMicNote");
  btn.disabled = true;
  note.textContent = keepFilterActive
    ? "Running verification sweep through active Room Filter..."
    : "Running sweep on your laptop speakers and mic...";
  $("captureStatus").textContent = keepFilterActive ? "Verifying live..." : "Sweeping room...";
  try {
    const resp = await postJson("/api/live/capture-sweep", {
      keep_filter_active: Boolean(keepFilterActive),
    });
    if (resp.scan) {
      applyScanData(resp.scan);
    }
    state.hasMeasured = true;
    setJourneyStep(keepFilterActive || state.pwLiveActive ? 3 : 1);
    $("capturePct").textContent = "100%";
    $("captureRingArc").style.strokeDashoffset = "0";
    $("captureStatus").textContent = keepFilterActive
      ? "Live filter verified!"
      : "Laptop sweep complete!";
    note.textContent = resp.message;
  } catch (err) {
    note.textContent = `Laptop sweep unavailable: ${err && err.message ? err.message : "check audio devices"}`;
    console.warn(err);
  } finally {
    btn.disabled = false;
  }
}

async function runVerifyAfter() {
  if (!state.scan || state.scan.is_simulated) return;
  if (state.scan.data_source === "measured_laptop_sweep") {
    await runLaptopSweep(true);
  } else {
    await recordBrowserMic(true);
  }
}

async function runMusicTune() {
  const btn = $("btnMusicTune");
  btn.disabled = true;
  $("musicLockRow").style.display = "flex";
  $("browserMicNote").textContent = "Listening to music balance...";
  try {
    const resp = await postJson("/api/live/music-tune", { duration_s: 3.0 });
    $("lockBass").classList.toggle("is-locked", resp.bass_locked);
    $("lockVocals").classList.toggle("is-locked", resp.vocals_locked);
    $("lockTreble").classList.toggle("is-locked", resp.treble_locked);
    $("browserMicNote").textContent = resp.status_text;
    if ($("proMusicCohOut")) {
      $("proMusicCohOut").textContent = `${resp.mean_coherence.toFixed(2)} (${resp.valid_pct.toFixed(0)}% valid)`;
    }
  } catch (err) {
    $("browserMicNote").textContent = "Play music or switch to the 15-Second Scan.";
    console.warn(err);
  } finally {
    btn.disabled = false;
  }
}

async function refreshPipeWireStatus() {
  try {
    const res = await fetch("/api/pipewire/status");
    const st = await res.json();
    state.pwLiveActive = Boolean(st.live_active);
    const label = st.live_active
      ? `LIVE (${st.band_count} bands)`
      : st.applied
      ? `Saved (${st.band_count} bands)`
      : "Off";
    if ($("pwStatusPill")) $("pwStatusPill").textContent = label;
    if ($("proPwStatusOut")) $("proPwStatusOut").textContent = label;
    if (state.scan && state.scan.action_plan) renderActionPlan(state.scan.action_plan);
    if (st.live_active) setJourneyStep(3);
  } catch (_) {}
}

async function applyPipeWire() {
  try {
    const st = await postJson("/api/pipewire/apply", {});
    $("magicExportFeedback").textContent = st.message;
    state.pwLiveActive = Boolean(st.live_active);
    refreshPipeWireStatus();
  } catch (err) {
    $("magicExportFeedback").textContent = "Could not apply Linux audio profile.";
  }
}

async function bypassPipeWire() {
  try {
    const st = await postJson("/api/pipewire/bypass", {});
    $("magicExportFeedback").textContent = st.message;
    state.pwLiveActive = false;
    refreshPipeWireStatus();
  } catch (err) {
    $("magicExportFeedback").textContent = "Could not turn off Linux audio profile.";
  }
}

initTabs();
initEvents();
checkHealth();
fetchRoomProfile();
refreshPipeWireStatus();
updateProvenanceBanner(null);
drawFrPlot(null);
fetchNextPreference();
