// Pure zero-dependency HTML5 Canvas 3D perspective Room Dollhouse renderer.
// Shows translucent room walls, floating ear-height 24x24 bass pressure slice,
// 3D L/R speakers, ghost target speaker move footprint, listening chair, and
// glowing first-reflection wall hotspots with bounce rays.

export class RoomDollhouse3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.yaw = -0.62;
    this.pitch = 0.56;
    this.zoom = 1.0;
    this.dragging = false;
    this.lastX = 0;
    this.lastY = 0;
    this.data = null;
    this.ghostSpeaker = null;
    this.reflections = [];
    this.micPos = [3.22, 2.05, 1.05];
    this.bindEvents();
  }

  bindEvents() {
    this.canvas.style.cursor = "grab";
    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
      this.canvas.style.cursor = "grabbing";
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.yaw += dx * 0.008;
      this.pitch = Math.max(0.18, Math.min(1.42, this.pitch + dy * 0.007));
      this.render();
    });
    const end = () => {
      this.dragging = false;
      this.canvas.style.cursor = "grab";
    };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", end);
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 0.92 : 1.08;
        this.zoom = Math.max(0.6, Math.min(2.0, this.zoom * factor));
        this.render();
      },
      { passive: false }
    );
  }

  resetView() {
    this.yaw = -0.62;
    this.pitch = 0.56;
    this.zoom = 1.0;
    this.render();
  }

  setState({ heatmap, micPos, ghostSpeaker, reflections }) {
    if (heatmap) this.data = heatmap;
    if (micPos) this.micPos = micPos;
    if (ghostSpeaker !== undefined) this.ghostSpeaker = ghostSpeaker;
    if (reflections) this.reflections = reflections;
    this.render();
  }

  heatColor(t, alpha = 0.72) {
    const c = Math.max(0, Math.min(1, t));
    // Deep teal/indigo nulls -> dark slate -> amber/coral peaks
    let r, g, b;
    if (c < 0.5) {
      const k = c * 2;
      r = Math.round(14 + k * 28);
      g = Math.round(165 - k * 90);
      b = Math.round(190 - k * 115);
    } else {
      const k = (c - 0.5) * 2;
      r = Math.round(42 + k * 208);
      g = Math.round(75 + k * 85 - k * k * 70);
      b = Math.round(75 - k * 45);
    }
    return `rgba(${r},${g},${b},${alpha})`;
  }

  project(x, y, z, lx, ly, lz) {
    // Center room at origin; z is up
    const cx = x - lx * 0.5;
    const cy = y - ly * 0.5;
    const cz = z - lz * 0.42;

    const cosY = Math.cos(this.yaw);
    const sinY = Math.sin(this.yaw);
    const rx = cx * cosY - cy * sinY;
    const ry = cx * sinY + cy * cosY;

    const cosP = Math.cos(this.pitch);
    const sinP = Math.sin(this.pitch);
    const py = ry * cosP - cz * sinP;
    const pz = ry * sinP + cz * cosP;

    const maxD = Math.max(lx, ly, lz);
    const camDist = maxD * 1.9;
    const persp = (camDist / (camDist + pz)) * this.zoom;
    const scale = (Math.min(this.canvas.width, this.canvas.height) * 0.62) / maxD;

    return {
      sx: this.canvas.width * 0.5 + rx * scale * persp,
      sy: this.canvas.height * 0.52 - py * scale * persp,
      depth: pz,
      scale: persp * scale,
    };
  }

  drawPoly(pts, fill, stroke, lineWidth = 1) {
    const ctx = this.ctx;
    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy)));
    ctx.closePath();
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
  }

  drawTower(x, y, h, lx, ly, lz, fillTop, fillSide, stroke) {
    const w = 0.14;
    const d = 0.14;
    const b = [
      this.project(x - w, y - d, 0, lx, ly, lz),
      this.project(x + w, y - d, 0, lx, ly, lz),
      this.project(x + w, y + d, 0, lx, ly, lz),
      this.project(x - w, y + d, 0, lx, ly, lz),
    ];
    const t = [
      this.project(x - w, y - d, h, lx, ly, lz),
      this.project(x + w, y - d, h, lx, ly, lz),
      this.project(x + w, y + d, h, lx, ly, lz),
      this.project(x - w, y + d, h, lx, ly, lz),
    ];
    this.drawPoly([b[0], b[1], t[1], t[0]], fillSide, stroke, 1);
    this.drawPoly([b[1], b[2], t[2], t[1]], fillSide, stroke, 1);
    this.drawPoly([b[2], b[3], t[3], t[2]], fillSide, stroke, 1);
    this.drawPoly([b[3], b[0], t[0], t[3]], fillSide, stroke, 1);
    this.drawPoly(t, fillTop, stroke, 1.3);
  }

  render() {
    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Subtle studio vignette
    const grad = ctx.createRadialGradient(W * 0.5, H * 0.5, 40, W * 0.5, H * 0.5, Math.max(W, H) * 0.65);
    grad.addColorStop(0, "rgba(28, 36, 52, 0.7)");
    grad.addColorStop(1, "rgba(10, 13, 18, 0.96)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    const lx = this.data ? this.data.lx : 4.8;
    const ly = this.data ? this.data.ly : 6.0;
    const lz = this.data ? this.data.lz : 2.7;
    const spkX = this.data ? this.data.spk_x : 1.14;
    const spkY = this.data ? this.data.spk_y : 1.15;
    const spkR_X = Math.max(0.25, lx - spkX);

    const p = (x, y, z) => this.project(x, y, z, lx, ly, lz);

    // Translucent floor
    this.drawPoly([p(0, 0, 0), p(lx, 0, 0), p(lx, ly, 0), p(0, ly, 0)], "rgba(20, 26, 36, 0.85)", "rgba(255,255,255,0.22)", 1.2);

    // Subtle back/side walls
    this.drawPoly([p(0, 0, 0), p(lx, 0, 0), p(lx, 0, lz), p(0, 0, lz)], "rgba(45, 212, 191, 0.04)", "rgba(255,255,255,0.12)", 1);
    this.drawPoly([p(0, 0, 0), p(0, ly, 0), p(0, ly, lz), p(0, 0, lz)], "rgba(245, 166, 35, 0.04)", "rgba(255,255,255,0.12)", 1);
    this.drawPoly([p(lx, 0, 0), p(lx, ly, 0), p(lx, ly, lz), p(lx, 0, lz)], "rgba(255, 255, 255, 0.025)", "rgba(255,255,255,0.09)", 1);

    // Ear-height 24x24 bass modal pressure slice
    const earZ = Math.min(lz * 0.48, 1.05);
    if (this.data && this.data.grid) {
      const ny = this.data.ny;
      const nx = this.data.nx;
      const span = Math.max(1e-6, this.data.max_db - this.data.min_db);
      const dx = lx / nx;
      const dy = ly / ny;
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const norm = (this.data.grid[iy][ix] - this.data.min_db) / span;
          const x0 = ix * dx;
          const y0 = iy * dy;
          this.drawPoly(
            [p(x0, y0, earZ), p(x0 + dx, y0, earZ), p(x0 + dx, y0 + dy, earZ), p(x0, y0 + dy, earZ)],
            this.heatColor(norm, 0.62),
            null
          );
        }
      }
    }

    // Ceiling wireframe
    this.drawPoly([p(0, 0, lz), p(lx, 0, lz), p(lx, ly, lz), p(0, ly, lz)], null, "rgba(255,255,255,0.16)", 1);
    // Vertical corner edges
    [[0, 0], [lx, 0], [lx, ly], [0, ly]].forEach(([x, y]) => {
      const a = p(x, y, 0);
      const b = p(x, y, lz);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.strokeStyle = "rgba(255,255,255,0.18)";
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    // First-reflection wall hotspots & rays (mirror points on side/front/floor walls)
    const mx = this.micPos[0];
    const my = this.micPos[1];
    const mz = earZ;
    const mirrorPoints = [
      { pt: [0, (spkY + my) * 0.48, earZ], label: "Side wall bounce", color: "#f87171" },
      { pt: [(spkX + mx) * 0.5, 0, earZ], label: "Front wall", color: "#f5a623" },
      { pt: [(spkX + mx) * 0.5, (spkY + my) * 0.5, 0], label: "Floor bounce", color: "#fbbf24" },
    ];
    const spkEar = p(spkX, spkY, earZ);
    const micEar = p(mx, my, mz);
    mirrorPoints.forEach((m) => {
      const mp = p(m.pt[0], m.pt[1], m.pt[2]);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = m.color;
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(spkEar.sx, spkEar.sy);
      ctx.lineTo(mp.sx, mp.sy);
      ctx.lineTo(micEar.sx, micEar.sy);
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(mp.sx, mp.sy, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = m.color;
      ctx.fill();
      ctx.strokeStyle = "#0b0e13";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    // Ghost target speaker footprint (from PI-BO placement coach)
    if (this.ghostSpeaker) {
      const gx = this.ghostSpeaker.x;
      const gy = this.ghostSpeaker.y;
      this.drawTower(
        gx,
        gy,
        1.05,
        lx,
        ly,
        lz,
        "rgba(45, 212, 191, 0.35)",
        "rgba(45, 212, 191, 0.14)",
        "rgba(45, 212, 191, 0.9)"
      );
      const gp = p(gx, gy, 0.55);
      ctx.beginPath();
      ctx.moveTo(spkEar.sx, spkEar.sy);
      ctx.lineTo(gp.sx, gp.sy);
      ctx.strokeStyle = "#2dd4bf";
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }

    // Active L/R speaker towers
    this.drawTower(spkX, spkY, 1.05, lx, ly, lz, "#f5a623", "rgba(245, 166, 35, 0.38)", "#fde68a");
    this.drawTower(spkR_X, spkY, 1.05, lx, ly, lz, "rgba(245, 166, 35, 0.72)", "rgba(245, 166, 35, 0.24)", "#f5a623");

    // Listening chair marker
    ctx.beginPath();
    ctx.arc(micEar.sx, micEar.sy, 8.5, 0, Math.PI * 2);
    ctx.fillStyle = "#0b0e13";
    ctx.fill();
    ctx.strokeStyle = "#2dd4bf";
    ctx.lineWidth = 2.8;
    ctx.stroke();
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("YOU", micEar.sx, micEar.sy - 16);

    // HUD footer inside canvas
    ctx.fillStyle = "rgba(226, 232, 240, 0.78)";
    ctx.font = "11px monospace";
    ctx.textAlign = "left";
    const fLabel = this.data ? `${Math.round(this.data.freq_hz)} Hz` : "68 Hz";
    const fsLabel = this.data ? `${Math.round(this.data.schroeder_hz)} Hz` : "—";
    ctx.fillText(
      `3D Room ${lx.toFixed(1)}×${ly.toFixed(1)}×${lz.toFixed(1)} m · Mode Slice ${fLabel} · f_S=${fsLabel} · Drag to orbit`,
      14,
      H - 14
    );
  }
}
