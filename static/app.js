/* Luxonis OAK-D Lite Interactive Web Studio Frontend */

const state = {
  activeTab: "studio",
  activeFeed: "spatial_ai",
  splitMode: false,
  measurePts: [],
  calibrationLoaded: false,
  settingsSynced: false,
  ispSynced: false,
};

function $(id) {
  return document.getElementById(id);
}

let toastTimer = null;
function showToast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  return res.json();
}

// =====================================================================
// Stream Connection Manager (avoids browser 6-connection MJPEG limit!)
// =====================================================================
const ALL_STREAM_IMGS = [
  "img-main",
  "img-split-left",
  "img-split-right",
  "img-vpu-edges",
  "img-vpu-features",
  "img-vpu-confidence",
  "img-vpu-anaglyph",
  "img-isp-rgb",
  "img-scan-preview",
];

function setStream(imgId, feed, fps = 15) {
  const el = $(imgId);
  if (!el) return;
  const target = feed ? `/stream/${feed}?fps=${fps}` : "";
  if (el.dataset.streamUrl !== target) {
    el.dataset.streamUrl = target;
    el.src = target;
  }
}

function updateActiveStreams() {
  // First clear streams not needed on active tab
  const keep = {};
  if (state.activeTab === "studio") {
    if (state.splitMode) {
      keep["img-split-left"] = ["spatial_ai", 14];
      keep["img-split-right"] = ["depth", 14];
    } else {
      keep["img-main"] = [state.activeFeed, 15];
    }
  } else if (state.activeTab === "vpu") {
    keep["img-vpu-edges"] = ["edges", 12];
    keep["img-vpu-features"] = ["features", 12];
    keep["img-vpu-confidence"] = ["confidence", 10];
    keep["img-vpu-anaglyph"] = ["anaglyph", 10];
  } else if (state.activeTab === "isp") {
    keep["img-isp-rgb"] = ["rgb", 15];
  } else if (state.activeTab === "scanner") {
    keep["img-scan-preview"] = ["depth", 8];
  }

  for (const id of ALL_STREAM_IMGS) {
    if (keep[id]) {
      setStream(id, keep[id][0], keep[id][1]);
    } else {
      setStream(id, null);
    }
  }
}

// =====================================================================
// Tabs & Feed Controls
// =====================================================================
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    state.activeTab = tab;
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tab}`);
    });
    updateActiveStreams();
    if (tab === "scanner") {
      refreshScansList();
      viewer3d.resize();
    } else if (tab === "telemetry") {
      loadCalibration();
    }
  });
});

document.querySelectorAll("#feed-selector .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    state.activeFeed = chip.dataset.feed;
    if (state.splitMode) {
      state.splitMode = false;
      $("stage-single").classList.remove("hidden");
      $("stage-split").classList.add("hidden");
      $("btn-split-toggle").textContent = "Split RGB / Depth";
    }
    document.querySelectorAll("#feed-selector .chip").forEach((c) => c.classList.toggle("active", c === chip));
    updateActiveStreams();
  });
});

$("btn-split-toggle").addEventListener("click", () => {
  state.splitMode = !state.splitMode;
  $("stage-single").classList.toggle("hidden", state.splitMode);
  $("stage-split").classList.toggle("hidden", !state.splitMode);
  $("btn-split-toggle").textContent = state.splitMode ? "Single Focus View" : "Split RGB / Depth";
  updateActiveStreams();
});

// Topbar actions
$("btn-snapshot").addEventListener("click", async () => {
  const res = await apiJson("/api/snapshot", { method: "POST" });
  if (res.ok) {
    showToast(`Saved 6-channel snapshot bundle (${res.timestamp}) to snapshots/`);
  } else {
    showToast(`Snapshot failed: ${res.error}`);
  }
});

$("btn-reconnect").addEventListener("click", async () => {
  showToast("Rebooting & reconnecting OAK-D Lite...");
  await apiJson("/api/reconnect", { method: "POST" });
});

// =====================================================================
// Click-to-Measure 3D Spatial Probe & 2-Point 3D Ruler
// =====================================================================
const overlayCanvas = $("overlay-measure");
const overlayCtx = overlayCanvas.getContext("2d");

function drawMeasureOverlay() {
  const rect = overlayCanvas.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;
  overlayCanvas.width = rect.width;
  overlayCanvas.height = rect.height;
  overlayCtx.clearRect(0, 0, rect.width, rect.height);

  const pts = state.measurePts;
  if (pts.length === 2) {
    const p1 = { x: pts[0].u_norm * rect.width, y: pts[0].v_norm * rect.height };
    const p2 = { x: pts[1].u_norm * rect.width, y: pts[1].v_norm * rect.height };
    overlayCtx.strokeStyle = "#34d399";
    overlayCtx.lineWidth = 2;
    overlayCtx.setLineDash([6, 4]);
    overlayCtx.beginPath();
    overlayCtx.moveTo(p1.x, p1.y);
    overlayCtx.lineTo(p2.x, p2.y);
    overlayCtx.stroke();
    overlayCtx.setLineDash([]);

    if (pts[1].ruler_mm != null) {
      const mx = (p1.x + p2.x) / 2;
      const my = (p1.y + p2.y) / 2;
      const label = `${pts[1].ruler_mm.toFixed(1)} mm (${(pts[1].ruler_mm / 10).toFixed(1)} cm)`;
      overlayCtx.font = "bold 13px monospace";
      const tw = overlayCtx.measureText(label).width + 12;
      overlayCtx.fillStyle = "rgba(11,15,23,0.85)";
      overlayCtx.fillRect(mx - tw / 2, my - 22, tw, 22);
      overlayCtx.strokeStyle = "#34d399";
      overlayCtx.strokeRect(mx - tw / 2, my - 22, tw, 22);
      overlayCtx.fillStyle = "#34d399";
      overlayCtx.fillText(label, mx - tw / 2 + 6, my - 7);
    }
  }

  pts.forEach((p, idx) => {
    const x = p.u_norm * rect.width;
    const y = p.v_norm * rect.height;
    const col = idx === 0 ? "#38bdf8" : "#fbbf24";
    overlayCtx.strokeStyle = col;
    overlayCtx.lineWidth = 2;
    overlayCtx.beginPath();
    overlayCtx.arc(x, y, 8, 0, Math.PI * 2);
    overlayCtx.stroke();
    overlayCtx.beginPath();
    overlayCtx.moveTo(x - 13, y);
    overlayCtx.lineTo(x + 13, y);
    overlayCtx.moveTo(x, y - 13);
    overlayCtx.lineTo(x, y + 13);
    overlayCtx.stroke();

    overlayCtx.font = "bold 12px monospace";
    overlayCtx.fillStyle = col;
    overlayCtx.fillText(`P${idx + 1} (${(p.z_mm / 1000).toFixed(2)}m)`, x + 12, y - 6);
  });
}

function renderMeasureSidebar() {
  const box = $("measure-readout");
  const pts = state.measurePts;
  if (!pts.length) {
    $("measure-badge").textContent = "Click video";
    box.innerHTML = `<div class="empty-note">Click any point on the live stream to measure calibrated 3D position in mm.</div>`;
    return;
  }
  $("measure-badge").textContent = `${pts.length}/2 pins`;
  let html = "";
  pts.forEach((p, idx) => {
    html += `
      <div class="measure-box mono">
        <div><strong>Pin ${idx + 1}</strong> @ px(${p.u}, ${p.v})</div>
        <div>X: ${p.x_mm >= 0 ? "+" : ""}${p.x_mm} mm &bull; Y: ${p.y_mm >= 0 ? "+" : ""}${p.y_mm} mm</div>
        <div>Depth Z: <strong>${p.z_mm} mm</strong> (${(p.z_mm / 1000).toFixed(2)} m)</div>
      </div>`;
  });
  if (pts.length === 2 && pts[1].ruler_mm != null) {
    html += `<div class="measure-ruler mono">3D Distance (P1 &harr; P2): ${pts[1].ruler_mm} mm (${(pts[1].ruler_mm / 10).toFixed(1)} cm)</div>`;
  }
  box.innerHTML = html;
}

overlayCanvas.addEventListener("click", async (ev) => {
  const rect = overlayCanvas.getBoundingClientRect();
  const u = (ev.clientX - rect.left) / rect.width;
  const v = (ev.clientY - rect.top) / rect.height;
  const ref = state.measurePts.length === 1 ? state.measurePts[0] : null;
  const res = await apiJson("/api/measure", {
    method: "POST",
    body: JSON.stringify({ u, v, ref }),
  });
  if (!res.valid) {
    showToast(res.error || "No valid stereo depth at clicked pixel");
    return;
  }
  if (state.measurePts.length >= 2) {
    state.measurePts = [res];
  } else {
    state.measurePts.push(res);
  }
  drawMeasureOverlay();
  renderMeasureSidebar();
});

$("btn-clear-measure").addEventListener("click", () => {
  state.measurePts = [];
  drawMeasureOverlay();
  renderMeasureSidebar();
});

window.addEventListener("resize", drawMeasureOverlay);

// =====================================================================
// Visualization Settings & VPU Settings
// =====================================================================
let settingsTimer = null;
function pushSettings(payload) {
  clearTimeout(settingsTimer);
  settingsTimer = setTimeout(() => {
    apiJson("/api/settings", { method: "POST", body: JSON.stringify(payload) });
  }, 80);
}

$("sel-colormap").addEventListener("change", (e) => pushSettings({ colormap: e.target.value }));
$("rng-dmin").addEventListener("input", (e) => {
  $("val-dmin").textContent = `${e.target.value} mm`;
  pushSettings({ depth_min_mm: Number(e.target.value) });
});
$("rng-dmax").addEventListener("input", (e) => {
  $("val-dmax").textContent = `${e.target.value} mm`;
  pushSettings({ depth_max_mm: Number(e.target.value) });
});
$("rng-blend").addEventListener("input", (e) => {
  $("val-blend").textContent = `${e.target.value}%`;
  pushSettings({ blend_alpha: Number(e.target.value) / 100 });
});
$("rng-conf").addEventListener("input", (e) => {
  $("val-conf").textContent = `${e.target.value}%`;
  pushSettings({ ai_confidence: Number(e.target.value) / 100 });
});
$("chk-ai-labels").addEventListener("change", (e) => pushSettings({ show_ai_labels: e.target.checked }));
$("sel-edge-style").addEventListener("change", (e) => pushSettings({ edge_style: e.target.value }));
$("rng-trails").addEventListener("input", (e) => {
  $("val-trails").textContent = e.target.value;
  pushSettings({ feature_trails: Number(e.target.value) });
});

// =====================================================================
// Live Camera Hardware ISP Controls
// =====================================================================
let ispTimer = null;
function sendIsp(payload) {
  clearTimeout(ispTimer);
  ispTimer = setTimeout(async () => {
    const res = await apiJson("/api/camera_control", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (!res.ok && res.error) showToast(`ISP Error: ${res.error}`);
  }, 80);
}

function updateIspDisabledStates() {
  const ae = $("chk-ae").checked;
  $("rng-exp-comp").disabled = !ae;
  $("rng-exp-us").disabled = ae;
  $("rng-iso").disabled = ae;
  const awb = $("chk-awb").checked;
  $("rng-wb").disabled = awb;
}

$("chk-ae").addEventListener("change", () => {
  updateIspDisabledStates();
  sendIsp({
    auto_exposure: $("chk-ae").checked,
    exposure_us: Number($("rng-exp-us").value),
    iso: Number($("rng-iso").value),
  });
});
$("rng-exp-comp").addEventListener("input", (e) => {
  $("val-exp-comp").textContent = e.target.value;
  sendIsp({ exp_comp: Number(e.target.value) });
});
$("rng-exp-us").addEventListener("input", (e) => {
  $("val-exp-us").textContent = `${e.target.value} µs`;
  sendIsp({ auto_exposure: false, exposure_us: Number(e.target.value), iso: Number($("rng-iso").value) });
});
$("rng-iso").addEventListener("input", (e) => {
  $("val-iso").textContent = e.target.value;
  sendIsp({ auto_exposure: false, exposure_us: Number($("rng-exp-us").value), iso: Number(e.target.value) });
});
$("chk-awb").addEventListener("change", () => {
  updateIspDisabledStates();
  sendIsp({ auto_wb: $("chk-awb").checked, wb_temp: Number($("rng-wb").value) });
});
$("rng-wb").addEventListener("input", (e) => {
  $("val-wb").textContent = `${e.target.value} K`;
  sendIsp({ auto_wb: false, wb_temp: Number(e.target.value) });
});

[
  ["rng-bright", "val-bright", "brightness"],
  ["rng-contrast", "val-contrast", "contrast"],
  ["rng-sat", "val-sat", "saturation"],
  ["rng-sharp", "val-sharp", "sharpness"],
  ["rng-luma", "val-luma", "luma_denoise"],
  ["rng-chroma", "val-chroma", "chroma_denoise"],
].forEach(([rngId, valId, key]) => {
  $(rngId).addEventListener("input", (e) => {
    $(valId).textContent = e.target.value;
    sendIsp({ [key]: Number(e.target.value) });
  });
});

$("btn-isp-reset").addEventListener("click", async () => {
  const res = await apiJson("/api/camera_control", {
    method: "POST",
    body: JSON.stringify({ reset: true }),
  });
  if (res.ok) {
    syncIspInputs(res.camera_control);
    showToast("Camera ISP reset to auto defaults");
  }
});

function syncIspInputs(c) {
  $("chk-ae").checked = !!c.auto_exposure;
  $("rng-exp-comp").value = c.exp_comp;
  $("val-exp-comp").textContent = c.exp_comp;
  $("rng-exp-us").value = c.exposure_us;
  $("val-exp-us").textContent = `${c.exposure_us} µs`;
  $("rng-iso").value = c.iso;
  $("val-iso").textContent = c.iso;
  $("chk-awb").checked = !!c.auto_wb;
  $("rng-wb").value = c.wb_temp;
  $("val-wb").textContent = `${c.wb_temp} K`;
  $("rng-bright").value = c.brightness; $("val-bright").textContent = c.brightness;
  $("rng-contrast").value = c.contrast; $("val-contrast").textContent = c.contrast;
  $("rng-sat").value = c.saturation; $("val-sat").textContent = c.saturation;
  $("rng-sharp").value = c.sharpness; $("val-sharp").textContent = c.sharpness;
  $("rng-luma").value = c.luma_denoise; $("val-luma").textContent = c.luma_denoise;
  $("rng-chroma").value = c.chroma_denoise; $("val-chroma").textContent = c.chroma_denoise;
  updateIspDisabledStates();
}

// =====================================================================
// Self-Contained Interactive 3D Point Cloud Canvas Viewer (No CDN)
// =====================================================================
const viewer3d = (() => {
  const canvas = $("canvas-3d");
  const ctx = canvas.getContext("2d");
  let pts = new Float32Array(0);
  let cols = new Uint8Array(0);
  let count = 0;
  let yaw = 0.45;
  let pitch = 0.22;
  let zoom = 1.0;
  let panX = 0;
  let panY = 0;
  let scaleBase = 1.0;
  let ptSize = 2.2;
  let autoSpin = false;
  let dragging = false;
  let dragMode = "orbit";
  let lastX = 0;
  let lastY = 0;

  function resize() {
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      canvas.width = rect.width;
      canvas.height = rect.height;
    }
  }

  function loadData(data, preserveCamera = false, hudPrefix = "") {
    count = data.count || 0;
    pts = new Float32Array(data.points || []);
    cols = new Uint8Array(data.colors || []);
    if (!preserveCamera) {
      let maxR = 100;
      for (let i = 0; i < count; i++) {
        const x = pts[i * 3], y = pts[i * 3 + 1], z = pts[i * 3 + 2];
        const r = Math.sqrt(x * x + y * y + z * z);
        if (r > maxR) maxR = r;
      }
      scaleBase = 230 / maxR;
      yaw = 0.25;
      pitch = 0.12;
      zoom = 1.0;
      panX = 0;
      panY = 0;
    }
    const dims = data.dimensions_mm || [0, 0, 0];
    const prefix = hudPrefix ? `${hudPrefix} • ` : `${data.source} • `;
    $("viewer-hud").textContent = `${prefix}${count.toLocaleString()} pts • ${dims[0]} × ${dims[1]} × ${dims[2]} mm`;
  }

  canvas.addEventListener("mousedown", (e) => {
    dragging = true;
    dragMode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
    lastX = e.clientX;
    lastY = e.clientY;
    autoSpin = false;
    $("btn-pc-spin").textContent = "Auto-Spin: Off";
  });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  window.addEventListener("mouseup", () => { dragging = false; });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragMode === "pan") {
      panX += dx;
      panY += dy;
    } else {
      yaw += dx * 0.008;
      pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.008));
    }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoom *= e.deltaY > 0 ? 0.9 : 1.1;
    zoom = Math.max(0.25, Math.min(5.0, zoom));
  }, { passive: false });

  function draw() {
    requestAnimationFrame(draw);
    if (state.activeTab !== "scanner") return;
    if (autoSpin && count > 0) yaw += 0.007;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (count === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No 3D point cloud loaded yet — capture live or select a saved scan.", w / 2, h / 2);
      ctx.textAlign = "left";
      return;
    }

    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const s = scaleBase * zoom;
    const cx = w / 2 + panX;
    const cy0 = h / 2 + panY;
    const camDist = 680;

    // Draw subtle coordinate axes
    const axes = [
      [[0, 0, 0], [100, 0, 0], "#f87171"],
      [[0, 0, 0], [0, 100, 0], "#34d399"],
      [[0, 0, 0], [0, 0, 100], "#38bdf8"],
    ];
    for (const [a, b, col] of axes) {
      const proj = (p) => {
        const x1 = p[0] * cy - p[2] * sy;
        const z1 = p[0] * sy + p[2] * cy;
        const y2 = p[1] * cp - z1 * sp;
        const z2 = p[1] * sp + z1 * cp;
        const persp = camDist / Math.max(80, camDist - z2 * s * 0.6);
        return [cx + x1 * s * persp, cy0 - y2 * s * persp];
      };
      const pa = proj(a), pb = proj(b);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pa[0], pa[1]);
      ctx.lineTo(pb[0], pb[1]);
      ctx.stroke();
    }

    // Painter's algorithm depth buckets for fast back-to-front rendering
    const projected = new Array(count);
    for (let i = 0; i < count; i++) {
      const px = pts[i * 3];
      const py = pts[i * 3 + 1];
      const pz = pts[i * 3 + 2];
      const x1 = px * cy - pz * sy;
      const z1 = px * sy + pz * cy;
      const y2 = py * cp - z1 * sp;
      const z2 = py * sp + z1 * cp;
      projected[i] = [x1, y2, z2, i];
    }
    projected.sort((a, b) => a[2] - b[2]);

    const sz = ptSize;
    for (let k = 0; k < count; k++) {
      const p = projected[k];
      const persp = camDist / Math.max(80, camDist - p[2] * s * 0.6);
      const sx = cx + p[0] * s * persp;
      const sy2 = cy0 - p[1] * s * persp;
      if (sx < -5 || sx > w + 5 || sy2 < -5 || sy2 > h + 5) continue;
      const idx = p[3] * 3;
      ctx.fillStyle = `rgb(${cols[idx]},${cols[idx + 1]},${cols[idx + 2]})`;
      ctx.fillRect(sx, sy2, sz, sz);
    }
  }

  requestAnimationFrame(draw);

  return {
    resize,
    loadData,
    setPointSize(v) { ptSize = v; },
    toggleSpin() {
      autoSpin = !autoSpin;
      $("btn-pc-spin").textContent = `Auto-Spin: ${autoSpin ? "On" : "Off"}`;
    },
    resetView() { yaw = 0.35; pitch = 0.18; zoom = 1.0; panX = 0; panY = 0; },
  };
})();

let livePcStreaming = false;
let livePcFirstFrame = true;
let livePcLastTs = 0;

function stopLivePcStream() {
  if (!livePcStreaming) return;
  livePcStreaming = false;
  const btn = $("btn-live-pc-stream");
  if (btn) {
    btn.textContent = "Live 3D Stream: Off";
    btn.classList.remove("btn-secondary");
    btn.classList.add("btn-primary");
  }
}

async function livePcStreamLoop() {
  while (livePcStreaming) {
    if (state.activeTab !== "scanner") {
      await new Promise((r) => setTimeout(r, 300));
      continue;
    }
    const maxMm = Number($("rng-pc-max").value);
    const t0 = performance.now();
    try {
      const res = await apiJson(`/api/pointcloud/live?min_mm=200&max_mm=${maxMm}&step=4&fixed_center=1`);
      if (res.ok && livePcStreaming) {
        const now = performance.now();
        const fps = livePcLastTs ? (1000 / Math.max(1, now - livePcLastTs)).toFixed(1) : "--";
        livePcLastTs = now;
        viewer3d.loadData(res, !livePcFirstFrame, `LIVE 3D (${fps} fps)`);
        livePcFirstFrame = false;
      }
    } catch (_) {
      // ignore transient poll hiccups
    }
    const elapsed = performance.now() - t0;
    const waitMs = Math.max(30, 140 - elapsed);
    await new Promise((r) => setTimeout(r, waitMs));
  }
}

$("btn-live-pc-stream").addEventListener("click", () => {
  if (livePcStreaming) {
    stopLivePcStream();
  } else {
    livePcStreaming = true;
    livePcFirstFrame = true;
    livePcLastTs = 0;
    const btn = $("btn-live-pc-stream");
    btn.textContent = "Live 3D Stream: ON";
    btn.classList.remove("btn-primary");
    btn.classList.add("btn-secondary");
    $("viewer-hud").textContent = "Starting continuous live 3D point cloud stream...";
    livePcStreamLoop();
  }
});

$("btn-live-pc").addEventListener("click", async () => {
  stopLivePcStream();
  const maxMm = Number($("rng-pc-max").value);
  $("viewer-hud").textContent = "Capturing live RGB-D 3D point cloud...";
  const res = await apiJson(`/api/pointcloud/live?min_mm=200&max_mm=${maxMm}&step=3`);
  if (res.ok) {
    viewer3d.loadData(res, false);
  } else {
    showToast(res.error || "Could not capture live point cloud");
  }
});

$("btn-dl-ply").addEventListener("click", () => {
  const maxMm = Number($("rng-pc-max").value);
  showToast("Exporting full-resolution colored .PLY point cloud...");
  window.location.href = `/api/pointcloud/live.ply?min_mm=200&max_mm=${maxMm}&step=1`;
});

$("btn-pc-spin").addEventListener("click", () => viewer3d.toggleSpin());
$("btn-pc-reset").addEventListener("click", () => viewer3d.resetView());
$("rng-ptsize").addEventListener("input", (e) => {
  $("val-ptsize").textContent = e.target.value;
  viewer3d.setPointSize(Number(e.target.value));
});
$("rng-pc-max").addEventListener("input", (e) => {
  $("val-pc-max").textContent = `${e.target.value} mm`;
});
$("rng-scan-frames").addEventListener("input", (e) => {
  $("val-scan-frames").textContent = e.target.value;
});

$("btn-start-scan").addEventListener("click", async () => {
  const payload = {
    name: $("inp-scan-name").value.trim() || "oak_scan",
    min_dist: Number($("inp-scan-min").value),
    max_dist: Number($("inp-scan-max").value),
    frames: Number($("rng-scan-frames").value),
  };
  const job = await apiJson("/api/scan/start", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  updateScanJobUI(job);
});

$("btn-refresh-scans").addEventListener("click", refreshScansList);

async function refreshScansList() {
  const data = await apiJson("/api/scans");
  const list = $("scan-list");
  if (!data.scans || !data.scans.length) {
    list.innerHTML = `<div class="empty-note">No scans found in scan_output/.</div>`;
    return;
  }
  list.innerHTML = data.scans
    .map((s) => {
      const links = Object.entries(s.files)
        .map(
          ([ext, meta]) =>
            `<a class="dl-link mono" href="/downloads/scans/${encodeURIComponent(meta.filename)}">.${ext.toUpperCase()} (${meta.size_kb} KB)</a>`
        )
        .join("");
      return `
        <div class="scan-item">
          <div class="scan-item-head">
            <strong class="mono">${s.name}</strong>
            <button class="btn btn-small btn-secondary" onclick="window.previewSavedScan('${s.name}')">View 3D</button>
          </div>
          <div class="scan-links">${links}</div>
        </div>`;
    })
    .join("");
}

window.previewSavedScan = async (name) => {
  stopLivePcStream();
  $("viewer-hud").textContent = `Loading ${name}...`;
  const res = await apiJson(`/api/scans/${encodeURIComponent(name)}/preview`);
  if (res.ok) {
    viewer3d.loadData(res, false);
  } else {
    showToast(res.error || "Failed to load scan preview");
  }
};

let lastScanStage = "idle";
function updateScanJobUI(job) {
  if (!job) return;
  const wrap = $("scan-progress");
  if (job.stage === "idle") {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  $("scan-progress-fill").style.width = `${job.progress || 0}%`;
  $("scan-progress-text").textContent = job.message || "";
  $("btn-start-scan").disabled = !!job.running;

  if (job.stage === "complete" && lastScanStage !== "complete") {
    showToast(job.message);
    refreshScansList();
    if (job.result && job.result.name) {
      window.previewSavedScan(job.result.name);
    }
  } else if (job.stage === "error" && lastScanStage !== "error") {
    showToast(`3D Scan failed: ${job.error}`);
  }
  lastScanStage = job.stage;
}

// =====================================================================
// Telemetry, Calibration & Sparkline Polling
// =====================================================================
async function loadCalibration() {
  const data = await apiJson("/api/calibration");
  const diag = data.diagnostics || {};
  const cal = data.calibration || {};

  if (diag.connected_cameras) {
    $("sensor-table").innerHTML = diag.connected_cameras
      .map(
        (c) => `
        <div class="info-row">
          <span><strong>${c.socket}</strong> &mdash; ${c.sensor_name}</span>
          <span class="mono muted">${c.width}&times;${c.height} (${c.has_autofocus ? "AF" : "Fixed"})</span>
        </div>`
      )
      .join("") +
      `<div class="info-row"><span><strong>AI Accelerator</strong></span><span class="mono">${data.ai_model}</span></div>`;
  }

  if (cal.rgb_intrinsics_640x480) {
    $("cal-baseline").textContent = `Baseline ${cal.baseline_cm} cm`;
    const K = cal.rgb_intrinsics_640x480;
    const matStr = K.matrix
      .map((row) => "[ " + row.map((v) => String(v).padStart(7, " ")).join("  ") + " ]")
      .join("\n");
    $("calib-details").innerHTML = `
      <div class="info-row"><span>RGB Horizontal FOV</span><span class="mono">${cal.fov_rgb_deg}&deg;</span></div>
      <div class="info-row"><span>Stereo Mono FOV (L / R)</span><span class="mono">${cal.fov_left_deg}&deg; / ${cal.fov_right_deg}&deg;</span></div>
      <div class="info-row"><span>RGB Focal Length (640&times;480)</span><span class="mono">fx=${K.fx}, fy=${K.fy}</span></div>
      <div class="info-row"><span>RGB Optical Center</span><span class="mono">cx=${K.cx}, cy=${K.cy}</span></div>
      <div class="matrix-box mono">K (CAM_A 640x480):\n${matStr}</div>
    `;
    state.calibrationLoaded = true;
  }
}

function drawTempSparkline(history) {
  const canvas = $("canvas-temp");
  if (!canvas || !history || history.length < 2) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const temps = history.map((p) => p.temp);
  const minT = Math.min(...temps, 20) - 2;
  const maxT = Math.max(...temps, 55) + 2;

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let i = 1; i <= 3; i++) {
    const y = (h / 4) * i;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((p, idx) => {
    const x = (idx / (history.length - 1)) * (w - 12) + 6;
    const y = h - 10 - ((p.temp - minT) / Math.max(1, maxT - minT)) * (h - 20);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px monospace";
  ctx.fillText(`${maxT.toFixed(0)}°C`, 6, 13);
  ctx.fillText(`${minT.toFixed(0)}°C`, 6, h - 5);
}

async function pollStatus() {
  try {
    const s = await apiJson("/api/status");

    // Topbar pills
    const dot = $("dot-state");
    dot.className = "dot" + (s.state === "streaming" ? " ok" : s.state === "error" ? " err" : "");
    $("txt-state").textContent = s.state === "streaming" ? "OAK-D Lite Live" : s.status_message;
    $("pill-fps").textContent = `RGB ${s.fps.rgb || 0} fps`;
    $("pill-temp").textContent = s.telemetry.temp_avg ? `${s.telemetry.temp_avg} °C` : "-- °C";
    $("pill-usb").textContent = `USB ${(s.diagnostics && s.diagnostics.usb_speed) || "--"}`;

    // Sync initial settings once
    if (!state.settingsSynced && s.settings) {
      $("sel-colormap").value = s.settings.colormap;
      $("rng-dmin").value = s.settings.depth_min_mm;
      $("val-dmin").textContent = `${s.settings.depth_min_mm} mm`;
      $("rng-dmax").value = s.settings.depth_max_mm;
      $("val-dmax").textContent = `${s.settings.depth_max_mm} mm`;
      $("rng-blend").value = Math.round(s.settings.blend_alpha * 100);
      $("val-blend").textContent = `${Math.round(s.settings.blend_alpha * 100)}%`;
      $("rng-conf").value = Math.round(s.settings.ai_confidence * 100);
      $("val-conf").textContent = `${Math.round(s.settings.ai_confidence * 100)}%`;
      $("chk-ai-labels").checked = !!s.settings.show_ai_labels;
      state.settingsSynced = true;
    }

    if (!state.ispSynced && s.camera_control) {
      syncIspInputs(s.camera_control);
      state.ispSynced = true;
    }

    // Spatial AI detections sidebar
    const dets = s.detections || [];
    $("det-count").textContent = `${dets.length} object${dets.length === 1 ? "" : "s"}`;
    if (dets.length) {
      $("det-list").innerHTML = dets
        .map(
          (d) => `
          <div class="det-item">
            <div>
              <div class="det-name">${d.label}</div>
              <div class="det-coords mono">Z: ${(d.z_mm / 1000).toFixed(2)}m &bull; X: ${(d.x_mm / 1000).toFixed(2)}m &bull; Y: ${(d.y_mm / 1000).toFixed(2)}m</div>
            </div>
            <div class="det-conf mono">${Math.round(d.confidence * 100)}%</div>
          </div>`
        )
        .join("");
    } else {
      $("det-list").innerHTML = `<div class="empty-note">No objects detected above ${Math.round(s.settings.ai_confidence * 100)}% confidence.</div>`;
    }

    // VPU badges
    $("fps-edge").textContent = `${s.fps.edge || 0} fps`;
    $("badge-features").textContent = `${s.feature_count || 0} pts (${s.fps.ft || 0} fps)`;

    // Scan job progress
    updateScanJobUI(s.scan_job);

    // Telemetry tab widgets
    const t = s.telemetry || {};
    $("tel-uptime").textContent = `Uptime ${Math.floor(s.uptime_sec || 0)}s`;
    $("tel-mxid").textContent = `MxID ${(s.diagnostics && s.diagnostics.device_id) || "--"}`;
    $("kpi-temp-avg").textContent = `${t.temp_avg || 0} °C`;
    $("kpi-temp-sub").textContent = `CSS ${t.temp_css || 0} / MSS ${t.temp_mss || 0} / UPA ${t.temp_upa || 0} / DSS ${t.temp_dss || 0}`;
    $("kpi-cpu-css").textContent = `${t.cpu_css || 0}%`;
    $("bar-cpu-css").style.width = `${Math.min(100, t.cpu_css || 0)}%`;
    $("kpi-cpu-mss").textContent = `${t.cpu_mss || 0}%`;
    $("bar-cpu-mss").style.width = `${Math.min(100, t.cpu_mss || 0)}%`;

    const setMem = (used, total, txtId, barId) => {
      $(txtId).textContent = `${used || 0} / ${total || 0} MB`;
      const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
      $(barId).style.width = `${pct}%`;
    };
    setMem(t.ddr_used_mb, t.ddr_total_mb, "txt-ddr", "bar-ddr");
    setMem(t.cmx_used_mb, t.cmx_total_mb, "txt-cmx", "bar-cmx");
    setMem(t.css_mem_used_mb, t.css_mem_total_mb, "txt-css-mem", "bar-css-mem");
    setMem(t.mss_mem_used_mb, t.mss_mem_total_mb, "txt-mss-mem", "bar-mss-mem");

    $("fps-grid").innerHTML = [
      ["RGB", s.fps.rgb],
      ["Depth", s.fps.depth],
      ["YOLO AI", s.fps.det],
      ["Edges", s.fps.edge],
      ["OptFlow", s.fps.ft],
    ]
      .map(([lbl, val]) => `<div class="fps-box"><span>${lbl}</span><strong>${val || 0}</strong></div>`)
      .join("");

    if (state.activeTab === "telemetry") {
      drawTempSparkline(s.temp_history);
      if (!state.calibrationLoaded && s.state === "streaming") {
        loadCalibration();
      }
    }
  } catch (err) {
    $("dot-state").className = "dot err";
    $("txt-state").textContent = "Server offline";
  }
}

// Startup
updateActiveStreams();
pollStatus();
setInterval(pollStatus, 1000);
