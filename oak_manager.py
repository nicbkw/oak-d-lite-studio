"""
Thread-safe supervisor and renderer for the Luxonis OAK-D Lite.
Runs the DepthAI hardware pipeline inside an isolated 'spawn' worker subprocess
(oak_worker.py) so libusb is ALWAYS 100% fresh on startup, disconnect, USB replug,
stall watchdog recovery, or manual Reconnect.
"""

import os
import time
import math
import threading
import multiprocessing as mp
from multiprocessing import shared_memory
from collections import deque
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

import oak_device
from oak_worker import (
    AI_MODEL_PRESETS,
    DEFAULT_AI_MODEL,
    FRAME_SPECS,
    validate_model_spec,
    worker_main,
)


COLORMAPS = {
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
    "bone": cv2.COLORMAP_BONE,
}

_PALETTE = [
    (255, 200, 40),
    (80, 235, 160),
    (90, 160, 255),
    (220, 120, 255),
    (60, 210, 255),
    (120, 255, 120),
    (110, 110, 255),
    (255, 150, 100),
]


class OakLiteManager:
    def __init__(
        self,
        scan_output_dir: str = "scan_output",
        snapshot_dir: str = "snapshots",
        ai_model: str = DEFAULT_AI_MODEL,
    ):
        self.scan_output_dir = scan_output_dir
        self.snapshot_dir = snapshot_dir
        os.makedirs(self.scan_output_dir, exist_ok=True)
        os.makedirs(self.snapshot_dir, exist_ok=True)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._reconnect_event = threading.Event()
        self._supervisor_thread: Optional[threading.Thread] = None

        # Spawn multiprocessing context (NEVER inherits libusb state)
        self._mp_ctx = mp.get_context("spawn")
        self._shm_lock = self._mp_ctx.Lock()
        self._shms: Dict[str, shared_memory.SharedMemory] = {}
        self._shm_arrays: Dict[str, np.ndarray] = {}
        self._shm_names: Dict[str, str] = {}

        self._worker_proc = None
        self._worker_cmd_q = None
        self._worker_event_q = None
        self._worker_stop_ev = None

        # Connection / lifecycle state
        self.state: str = "initializing"
        self.status_message: str = "Starting OAK-D Lite supervisor..."
        self.error_message: Optional[str] = None
        self.started_at: float = time.time()
        self.reconnect_count: int = 0

        # Hardware diagnostics & calibration
        self.diagnostics: Dict[str, Any] = {}
        self.calibration: Dict[str, Any] = {}
        self.intrinsics: Optional[np.ndarray] = None
        self.class_names: List[str] = []
        self.ai_model: str = (ai_model or DEFAULT_AI_MODEL).strip()
        self.active_model_meta: Dict[str, Any] = {
            "id": self.ai_model,
            "source": "model_zoo",
            "input_size": None,
            "class_count": 0,
        }

        # Live camera control state
        self.camera_control_state: Dict[str, Any] = {
            "auto_exposure": True,
            "exposure_us": 10000,
            "iso": 400,
            "exp_comp": 0,
            "auto_wb": True,
            "wb_temp": 4500,
            "brightness": 0,
            "contrast": 0,
            "saturation": 0,
            "sharpness": 1,
            "luma_denoise": 1,
            "chroma_denoise": 1,
        }

        # Visualization settings
        self.settings: Dict[str, Any] = {
            "colormap": "turbo",
            "depth_min_mm": 250,
            "depth_max_mm": 3500,
            "blend_alpha": 0.45,
            "ai_confidence": 0.45,
            "show_ai_labels": True,
            "edge_style": "cyan",
            "feature_trails": 12,
        }

        # Frame sequence & FPS tracking
        self._frame_seq: Dict[str, int] = {k: 0 for k in FRAME_SPECS}
        self._fps: Dict[str, float] = {"rgb": 0.0, "depth": 0.0, "det": 0.0, "edge": 0.0, "ft": 0.0}
        self._last_worker_activity: float = 0.0
        self._last_frame_progress_at: float = 0.0
        self._last_seen_rgb_seq: int = 0

        # Detections & feature trails
        self._detections: List[Dict[str, Any]] = []
        self._feature_trails: Dict[int, deque] = {}
        self._active_feature_count: int = 0

        # SystemLogger telemetry
        self._telemetry: Dict[str, Any] = {
            "temp_avg": 0.0,
            "temp_css": 0.0,
            "temp_mss": 0.0,
            "temp_upa": 0.0,
            "temp_dss": 0.0,
            "cpu_css": 0.0,
            "cpu_mss": 0.0,
            "ddr_used_mb": 0.0,
            "ddr_total_mb": 0.0,
            "cmx_used_mb": 0.0,
            "cmx_total_mb": 0.0,
            "css_mem_used_mb": 0.0,
            "css_mem_total_mb": 0.0,
            "mss_mem_used_mb": 0.0,
            "mss_mem_total_mb": 0.0,
            "updated_at": 0.0,
        }
        self._temp_history: deque = deque(maxlen=60)

        # 3D scan background job state
        self._scan_lock = threading.Lock()
        self.scan_job: Dict[str, Any] = {
            "running": False,
            "progress": 0,
            "stage": "idle",
            "message": "Ready to scan",
            "result": None,
            "error": None,
        }

    # ------------------------------------------------------------------
    # Shared Memory Lifecycle (lazy allocation + leak-free cleanup)
    # ------------------------------------------------------------------
    def _ensure_shm(self):
        with self._shm_lock:
            if len(self._shms) == len(FRAME_SPECS):
                return
            for key, (shape, dtype) in FRAME_SPECS.items():
                if key in self._shms:
                    continue
                nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
                shm = shared_memory.SharedMemory(create=True, size=nbytes)
                arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
                arr.fill(0)
                self._shms[key] = shm
                self._shm_arrays[key] = arr
                self._shm_names[key] = shm.name

    def _release_shm(self):
        with self._shm_lock:
            # Drop NumPy array views referencing shm.buf BEFORE calling close()
            # to avoid BufferError("cannot close exported pointers exist").
            self._shm_arrays.clear()
            self._shm_names.clear()
            shms = list(self._shms.values())
            self._shms.clear()
        for shm in shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Lifecycle & Isolated Subprocess Supervisor
    # ------------------------------------------------------------------
    def start(self):
        if self._supervisor_thread and self._supervisor_thread.is_alive():
            return
        self._ensure_shm()
        self._stop_event.clear()
        self._supervisor_thread = threading.Thread(
            target=self._supervisor_loop, name="oak-supervisor", daemon=True
        )
        self._supervisor_thread.start()

    def stop(self):
        self._stop_event.set()
        self._reconnect_event.set()
        self._terminate_worker()
        if self._supervisor_thread and self._supervisor_thread.is_alive():
            self._supervisor_thread.join(timeout=5.0)
        self._release_shm()

    def reconnect(self):
        with self._lock:
            self.state = "reconnecting"
            self.status_message = "Restarting isolated OAK-D Lite worker subprocess..."
            self.error_message = None
            self.reconnect_count += 1
        self._reconnect_event.set()

    def _spawn_worker(self):
        self._terminate_worker()
        self._ensure_shm()
        self._worker_cmd_q = self._mp_ctx.Queue(maxsize=32)
        self._worker_event_q = self._mp_ctx.Queue(maxsize=128)
        self._worker_stop_ev = self._mp_ctx.Event()

        with self._lock:
            isp_copy = dict(self.camera_control_state)
            model_spec = self.ai_model
            self._frame_seq = {k: 0 for k in FRAME_SPECS}
            self._last_seen_rgb_seq = 0
            self._fps = {"rgb": 0.0, "depth": 0.0, "det": 0.0, "edge": 0.0, "ft": 0.0}
            self._detections = []
            self._feature_trails = {}
            self._active_feature_count = 0
            self._last_worker_activity = time.time()
            self._last_frame_progress_at = time.time()

        self._worker_proc = self._mp_ctx.Process(
            target=worker_main,
            args=(
                self._shm_names,
                self._shm_lock,
                self._worker_cmd_q,
                self._worker_event_q,
                self._worker_stop_ev,
                isp_copy,
                os.getpid(),
                model_spec,
            ),
            name="oak-worker",
            daemon=True,
        )
        self._worker_proc.start()

    def _terminate_worker(self):
        proc = self._worker_proc
        stop_ev = self._worker_stop_ev
        self._worker_proc = None
        self._worker_cmd_q = None
        self._worker_event_q = None
        self._worker_stop_ev = None

        if stop_ev is not None:
            try:
                stop_ev.set()
            except Exception:
                pass

        if proc is not None and proc.is_alive():
            proc.join(timeout=2.5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)

    def _drain_worker_events(self):
        q = self._worker_event_q
        if q is None:
            return
        while True:
            try:
                ev = q.get_nowait()
            except Exception:
                break
            now = time.time()
            self._last_worker_activity = now
            etype = ev.get("type")
            payload = ev.get("payload", {})

            if etype == "state":
                with self._lock:
                    self.state = payload.get("state", self.state)
                    self.status_message = payload.get("message", self.status_message)

            elif etype == "ready":
                with self._lock:
                    self.diagnostics = payload.get("diagnostics", {})
                    self.calibration = payload.get("calibration", {})
                    intr = payload.get("intrinsics")
                    self.intrinsics = np.array(intr, dtype=np.float64) if intr is not None else None
                    self.class_names = payload.get("class_names", [])
                    model_meta = payload.get("ai_model") or {}
                    self.active_model_meta = {
                        "id": model_meta.get("id", self.ai_model),
                        "source": model_meta.get("source", "model_zoo"),
                        "input_size": model_meta.get("input_size"),
                        "class_count": model_meta.get("class_count", len(self.class_names)),
                    }
                    ver = self.diagnostics.get("depthai_version", "")
                    self.state = "streaming"
                    self.error_message = None
                    self.status_message = f"OAK-D Lite Live ({self.active_model_meta['id']}, DepthAI {ver})"
                    self._last_frame_progress_at = now

            elif etype == "heartbeat":
                seq = payload.get("seq", {})
                fps = payload.get("fps", {})
                with self._lock:
                    self._frame_seq.update(seq)
                    rgb_fps = fps.get("rgb", 0.0)
                    self._fps = {
                        "rgb": rgb_fps,
                        "depth": fps.get("depth", 0.0),
                        "det": fps.get("det", 0.0),
                        "edge": rgb_fps,
                        "ft": fps.get("ft", 0.0),
                    }
                    if seq.get("rgb", 0) > self._last_seen_rgb_seq:
                        self._last_seen_rgb_seq = seq.get("rgb", 0)
                        self._last_frame_progress_at = now

            elif etype == "detections":
                with self._lock:
                    self._detections = payload.get("detections", [])

            elif etype == "features":
                feats = payload.get("features", [])
                with self._lock:
                    max_trail = max(2, int(self.settings.get("feature_trails", 12)))
                    active_ids = set()
                    for fid, x, y in feats:
                        active_ids.add(fid)
                        if fid not in self._feature_trails:
                            self._feature_trails[fid] = deque(maxlen=max_trail)
                        elif self._feature_trails[fid].maxlen != max_trail:
                            self._feature_trails[fid] = deque(self._feature_trails[fid], maxlen=max_trail)
                        self._feature_trails[fid].append((x, y))
                    stale = [fid for fid in self._feature_trails if fid not in active_ids]
                    for fid in stale:
                        del self._feature_trails[fid]
                    self._active_feature_count = len(active_ids)

            elif etype == "telemetry":
                tel = payload.get("telemetry", {})
                with self._lock:
                    self._telemetry = tel
                    self._temp_history.append(
                        {"t": round(now - self.started_at, 1), "temp": tel.get("temp_avg", 0.0)}
                    )

            elif etype == "isp_state":
                with self._lock:
                    self.camera_control_state.update(payload.get("camera_control", {}))

            elif etype == "error":
                with self._lock:
                    self.state = "error"
                    self.error_message = payload.get("error", "Unknown worker error")
                    self.status_message = f"Recovering after error: {self.error_message}"

    def _supervisor_loop(self):
        while not self._stop_event.is_set():
            self._reconnect_event.clear()

            # 1. Check physical USB presence & /dev/bus/usb device node accessibility
            usb_status = oak_device.check_usb_device_status()
            if usb_status["status"] == "not_found":
                if not oak_device.is_device_attached(timeout_sec=1.5):
                    with self._lock:
                        self.state = "waiting_for_device"
                        self.status_message = "OAK-D Lite disconnected — waiting for USB connection..."
                        self.error_message = None
                        self._fps = {"rgb": 0.0, "depth": 0.0, "det": 0.0, "edge": 0.0, "ft": 0.0}
                    self._reconnect_event.wait(timeout=1.5)
                    continue
                usb_status = oak_device.check_usb_device_status()

            if usb_status["status"] in ("missing_node", "permission_denied"):
                with self._lock:
                    self.state = "error"
                    self.error_message = usb_status["message"]
                    self.status_message = usb_status["message"]
                    self._fps = {"rgb": 0.0, "depth": 0.0, "det": 0.0, "edge": 0.0, "ft": 0.0}
                self._reconnect_event.wait(timeout=2.0)
                continue

            # 2. Spawn fresh isolated worker process (clean libusb!)
            self._spawn_worker()
            boot_started = time.time()

            # 3. Monitor worker health, events, stalls, and manual reconnect
            while not self._stop_event.is_set() and not self._reconnect_event.is_set():
                self._drain_worker_events()

                proc = self._worker_proc
                if proc is None or not proc.is_alive():
                    break

                now = time.time()
                with self._lock:
                    cur_state = self.state
                    frame_age = now - self._last_frame_progress_at

                # Watchdog 1: Boot timeout (55s)
                if cur_state in ("booting", "initializing", "reconnecting") and (now - boot_started > 55.0):
                    with self._lock:
                        self.state = "reconnecting"
                        self.status_message = "Boot timed out — retrying with fresh USB worker..."
                    break

                # Watchdog 2: Stream stall detector (no new frames for >9s)
                if cur_state == "streaming" and frame_age > 9.0:
                    with self._lock:
                        self.state = "reconnecting"
                        self.status_message = "Stream froze — auto-recovering OAK-D Lite..."
                        self.reconnect_count += 1
                    break

                time.sleep(0.05)

            # Drain any final error events before cleanup
            self._drain_worker_events()
            self._terminate_worker()

            if self._stop_event.is_set():
                break

            # Wait briefly for USB link to drop 03e7:f63b and settle back to 03e7:2485
            with self._lock:
                if self.state not in ("waiting_for_device",):
                    self.state = "reconnecting"
                    self.status_message = "Resetting USB link before auto-reconnect..."
            settle_until = time.time() + 4.0
            while time.time() < settle_until and not self._stop_event.is_set():
                if not oak_device.is_device_booted():
                    break
                time.sleep(0.3)
            time.sleep(1.0)

    # ------------------------------------------------------------------
    # Safe Frame Copy Helpers
    # ------------------------------------------------------------------
    def _read_frame(self, key: str) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame_seq.get(key, 0) == 0:
                return None
        with self._shm_lock:
            arr = self._shm_arrays.get(key)
            return arr.copy() if arr is not None else None

    def _read_frames(self, keys: List[str]) -> Dict[str, Optional[np.ndarray]]:
        with self._lock:
            ready = {k: self._frame_seq.get(k, 0) > 0 for k in keys}
        out: Dict[str, Optional[np.ndarray]] = {}
        with self._shm_lock:
            for k in keys:
                arr = self._shm_arrays.get(k) if ready[k] else None
                out[k] = arr.copy() if arr is not None else None
        return out

    # ------------------------------------------------------------------
    # Status, Calibration, Settings & Live ISP Control
    # ------------------------------------------------------------------
    def get_model_info(self) -> Dict[str, Any]:
        with self._lock:
            preset = next((p for p in AI_MODEL_PRESETS if p["id"] == self.ai_model), None)
            display_name = preset["name"] if preset else os.path.basename(self.ai_model)
            return {
                "model": self.ai_model,
                "display_name": display_name,
                "source": self.active_model_meta.get("source", "model_zoo"),
                "input_size": self.active_model_meta.get("input_size")
                or (preset["input_size"] if preset else None),
                "class_count": len(self.class_names),
                "switching": self.state in ("booting", "reconnecting"),
                "presets": list(AI_MODEL_PRESETS),
            }

    def set_ai_model(self, model_spec: str) -> Dict[str, Any]:
        """Switch the active Spatial AI model and trigger an isolated worker reload."""
        validated = validate_model_spec(model_spec)
        with self._lock:
            changed = validated != self.ai_model
            self.ai_model = validated
            if changed:
                self.state = "reconnecting"
                self.status_message = f"Switching Spatial AI model to {validated}..."
                self.error_message = None
                self.reconnect_count += 1
                self._detections = []
        if changed:
            self._reconnect_event.set()
        return {**self.get_model_info(), "changed": changed}

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            min_conf = float(self.settings.get("ai_confidence", 0.45))
            filtered_dets = [d for d in self._detections if d["confidence"] >= min_conf]
            return {
                "state": self.state,
                "status_message": self.status_message,
                "error_message": self.error_message,
                "uptime_sec": round(time.time() - self.started_at, 1),
                "reconnect_count": self.reconnect_count,
                "diagnostics": self.diagnostics,
                "telemetry": self._telemetry,
                "temp_history": list(self._temp_history),
                "fps": dict(self._fps),
                "detections": filtered_dets,
                "feature_count": self._active_feature_count,
                "settings": dict(self.settings),
                "camera_control": dict(self.camera_control_state),
                "scan_job": dict(self.scan_job),
                "ai_model": self.get_model_info(),
            }

    def get_calibration(self) -> Dict[str, Any]:
        with self._lock:
            ver = self.diagnostics.get("depthai_version", "3.x")
            minfo = self.get_model_info()
            cls_str = f"{minfo['class_count']} classes, " if minfo["class_count"] else ""
            return {
                "diagnostics": self.diagnostics,
                "calibration": self.calibration,
                "num_ai_classes": len(self.class_names),
                "ai_model": f"{minfo['display_name']} ({minfo['model']} — {cls_str}DepthAI {ver} Myriad X)",
                "ai_model_info": minfo,
            }

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if "colormap" in updates and updates["colormap"] in COLORMAPS:
                self.settings["colormap"] = updates["colormap"]
            if "depth_min_mm" in updates:
                self.settings["depth_min_mm"] = max(50, min(8000, int(updates["depth_min_mm"])))
            if "depth_max_mm" in updates:
                self.settings["depth_max_mm"] = max(200, min(12000, int(updates["depth_max_mm"])))
            if self.settings["depth_max_mm"] <= self.settings["depth_min_mm"]:
                self.settings["depth_max_mm"] = self.settings["depth_min_mm"] + 200
            if "blend_alpha" in updates:
                self.settings["blend_alpha"] = max(0.0, min(1.0, float(updates["blend_alpha"])))
            if "ai_confidence" in updates:
                self.settings["ai_confidence"] = max(0.25, min(0.95, float(updates["ai_confidence"])))
            if "show_ai_labels" in updates:
                self.settings["show_ai_labels"] = bool(updates["show_ai_labels"])
            if "edge_style" in updates and updates["edge_style"] in ("cyan", "green", "gray"):
                self.settings["edge_style"] = updates["edge_style"]
            if "feature_trails" in updates:
                self.settings["feature_trails"] = max(2, min(30, int(updates["feature_trails"])))
            return dict(self.settings)

    def apply_camera_control(self, params: Dict[str, Any]) -> Dict[str, Any]:
        cmd_q = self._worker_cmd_q
        with self._lock:
            if self.state != "streaming" or cmd_q is None:
                raise RuntimeError("Camera pipeline is not currently streaming.")
            if params.get("reset"):
                self.camera_control_state = {
                    "auto_exposure": True,
                    "exposure_us": 10000,
                    "iso": 400,
                    "exp_comp": 0,
                    "auto_wb": True,
                    "wb_temp": 4500,
                    "brightness": 0,
                    "contrast": 0,
                    "saturation": 0,
                    "sharpness": 1,
                    "luma_denoise": 1,
                    "chroma_denoise": 1,
                }
            else:
                for k in self.camera_control_state:
                    if k in params:
                        self.camera_control_state[k] = params[k]
            state_copy = dict(self.camera_control_state)

        cmd_q.put({"type": "camera_control", "params": params})
        return state_copy

    # ------------------------------------------------------------------
    # Frame Rendering for All 12 Visualization Streams
    # ------------------------------------------------------------------
    def _placeholder_frame(self, title: str, subtitle: str = "") -> np.ndarray:
        img = np.full((480, 640, 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(img, title, (36, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 220, 210), 2, cv2.LINE_AA)
        if subtitle:
            cv2.putText(img, subtitle[:68], (36, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 175, 195), 1, cv2.LINE_AA)
        return img

    def _colorize_depth(self, depth: np.ndarray, min_mm: int, max_mm: int, cmap_name: str) -> np.ndarray:
        cmap = COLORMAPS.get(cmap_name, cv2.COLORMAP_TURBO)
        d = depth.astype(np.float32)
        valid = (d >= min_mm) & (d <= max_mm)
        span = max(1.0, float(max_mm - min_mm))
        norm = np.clip((max_mm - d) / span * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(norm, cmap)
        colored[~valid] = (14, 16, 22)
        return colored

    def _draw_spatial_detections(self, img: np.ndarray, dets: List[Dict[str, Any]], show_labels: bool) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        for d in dets:
            x1 = int(d["xmin"] * w)
            y1 = int(d["ymin"] * h)
            x2 = int(d["xmax"] * w)
            y2 = int(d["ymax"] * h)
            color = _PALETTE[d["label_id"] % len(_PALETTE)]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cl = min(14, max(4, (x2 - x1) // 5))
            cv2.line(out, (x1, y1), (x1 + cl, y1), (255, 255, 255), 2)
            cv2.line(out, (x1, y1), (x1, y1 + cl), (255, 255, 255), 2)

            if show_labels:
                dist_m = d["z_mm"] / 1000.0
                header = f"{d['label']} {int(d['confidence']*100)}%"
                spatial_txt = f"Z:{dist_m:.2f}m  X:{d['x_mm']/1000:+.2f}m  Y:{d['y_mm']/1000:+.2f}m"
                (tw1, th1), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                (tw2, th2), _ = cv2.getTextSize(spatial_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                bw = max(tw1, tw2) + 10
                bh = th1 + th2 + 12
                by = max(0, y1 - bh - 2)
                overlay = out.copy()
                cv2.rectangle(overlay, (x1, by), (min(w - 1, x1 + bw), by + bh), (12, 16, 24), -1)
                cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
                cv2.rectangle(out, (x1, by), (min(w - 1, x1 + bw), by + bh), color, 1)
                cv2.putText(out, header, (x1 + 5, by + th1 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
                cv2.putText(
                    out,
                    spatial_txt,
                    (x1 + 5, by + th1 + th2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (220, 232, 245),
                    1,
                    cv2.LINE_AA,
                )
        return out

    def render_feed(self, feed: str) -> np.ndarray:
        with self._lock:
            state = self.state
            status_msg = self.status_message
            settings = dict(self.settings)
            min_conf = float(settings["ai_confidence"])
            dets = [d for d in self._detections if d["confidence"] >= min_conf]
            trails = {k: list(v) for k, v in self._feature_trails.items()}
            K = self.intrinsics.copy() if self.intrinsics is not None else None
            baseline_cm = float(self.calibration.get("baseline_cm", 7.5))

        if state != "streaming":
            return self._placeholder_frame(f"OAK-D Lite: {state.replace('_', ' ').upper()}", status_msg)

        cmap = settings["colormap"]
        dmin = int(settings["depth_min_mm"])
        dmax = int(settings["depth_max_mm"])

        if feed == "rgb":
            rgb = self._read_frame("rgb")
            return rgb if rgb is not None else self._placeholder_frame("RGB Stream", "Waiting for frames...")

        if feed == "spatial_ai":
            rgb = self._read_frame("rgb")
            if rgb is None:
                return self._placeholder_frame("Spatial AI", "Waiting for RGB frames...")
            return self._draw_spatial_detections(rgb, dets, bool(settings["show_ai_labels"]))

        if feed == "depth":
            depth = self._read_frame("depth")
            if depth is None:
                return self._placeholder_frame("Depth Stream", "Waiting for depth frames...")
            vis = self._colorize_depth(depth, dmin, dmax, cmap)
            cv2.putText(
                vis,
                f"Metric Depth: {dmin}mm - {dmax}mm ({cmap})",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 245, 255),
                1,
                cv2.LINE_AA,
            )
            return vis

        if feed == "disparity":
            depth = self._read_frame("depth")
            if depth is None:
                return self._placeholder_frame("Disparity", "Waiting for depth frames...")
            # Derived from hardware metric depth + factory calibration (saves 600KB/frame on USB 2.0)
            fx = float(K[0, 0]) if K is not None else 450.0
            baseline_mm = baseline_cm * 10.0
            d_f = depth.astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                disp = np.where(d_f > 100.0, (baseline_mm * fx) / d_f, 0.0)
            norm = np.clip(disp * (255.0 / 95.0), 0, 255).astype(np.uint8)
            vis = cv2.applyColorMap(norm, COLORMAPS.get(cmap, cv2.COLORMAP_TURBO))
            vis[d_f <= 100.0] = (14, 16, 22)
            cv2.putText(
                vis,
                "Calibrated Stereo Disparity (px)",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 245, 255),
                1,
                cv2.LINE_AA,
            )
            return vis

        if feed == "blend":
            frames = self._read_frames(["rgb", "depth"])
            rgb, depth = frames["rgb"], frames["depth"]
            if rgb is None or depth is None:
                return self._placeholder_frame("RGB + Depth Blend", "Waiting for frames...")
            dvis = self._colorize_depth(depth, dmin, dmax, cmap)
            alpha = float(settings["blend_alpha"])
            blended = cv2.addWeighted(rgb, 1.0 - alpha, dvis, alpha, 0)
            return self._draw_spatial_detections(blended, dets, bool(settings["show_ai_labels"]))

        if feed == "left":
            left = self._read_frame("left")
            if left is None:
                return self._placeholder_frame("Left Mono (OV7251)", "Waiting for frames...")
            return cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)

        if feed == "right":
            right = self._read_frame("right")
            if right is None:
                return self._placeholder_frame("Right Mono (OV7251)", "Waiting for frames...")
            return cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)

        if feed == "anaglyph":
            frames = self._read_frames(["left", "right"])
            left, right = frames["left"], frames["right"]
            if left is None or right is None:
                return self._placeholder_frame("3D Stereo Anaglyph", "Waiting for stereo pair...")
            anaglyph = np.zeros((left.shape[0], left.shape[1], 3), dtype=np.uint8)
            anaglyph[:, :, 2] = left
            anaglyph[:, :, 1] = right
            anaglyph[:, :, 0] = right
            cv2.putText(
                anaglyph,
                "Red-Cyan 3D Stereo Anaglyph (7.5cm Baseline)",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 240, 255),
                1,
                cv2.LINE_AA,
            )
            return anaglyph

        if feed == "edges":
            left = self._read_frame("left")
            if left is None:
                return self._placeholder_frame("Sobel Edge Detector", "Waiting for frames...")
            gx = cv2.Sobel(left, cv2.CV_16S, 1, 0, ksize=3)
            gy = cv2.Sobel(left, cv2.CV_16S, 0, 1, ksize=3)
            edge = cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0)
            style = settings.get("edge_style", "cyan")
            if style == "gray":
                out = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
            else:
                out = np.zeros((edge.shape[0], edge.shape[1], 3), dtype=np.uint8)
                if style == "cyan":
                    out[:, :, 0] = edge
                    out[:, :, 1] = (edge.astype(np.float32) * 0.92).astype(np.uint8)
                    out[:, :, 2] = (edge.astype(np.float32) * 0.15).astype(np.uint8)
                else:
                    out[:, :, 1] = edge
                    out[:, :, 0] = (edge.astype(np.float32) * 0.35).astype(np.uint8)
            cv2.putText(
                out,
                "Sobel Edge Map (OV7251 Stereo Stream)",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (220, 245, 255),
                1,
                cv2.LINE_AA,
            )
            return out

        if feed == "features":
            left = self._read_frame("left")
            if left is None:
                return self._placeholder_frame("On-Chip Optical Flow", "Waiting for frames...")
            out = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
            out = (out.astype(np.float32) * 0.72).astype(np.uint8)
            for pts in trails.values():
                if len(pts) >= 2:
                    for i in range(1, len(pts)):
                        p0 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                        p1 = (int(pts[i][0]), int(pts[i][1]))
                        cv2.line(out, p0, p1, (255, 210, 40), 1, cv2.LINE_AA)
                if pts:
                    cur = (int(pts[-1][0]), int(pts[-1][1]))
                    cv2.circle(out, cur, 3, (70, 255, 160), -1, cv2.LINE_AA)
            cv2.putText(
                out,
                f"Myriad X Optical Flow FeatureTracker ({len(trails)} pts)",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (140, 255, 200),
                1,
                cv2.LINE_AA,
            )
            return out

        if feed == "confidence":
            depth = self._read_frame("depth")
            if depth is None:
                return self._placeholder_frame("Stereo Depth Coverage", "Waiting for depth frames...")
            # Local stereo match density & smoothness map (derived from LR-checked depth)
            valid = ((depth > 150) & (depth < 10000)).astype(np.float32)
            density = cv2.GaussianBlur(valid, (9, 9), 0)
            vis = cv2.applyColorMap(np.clip(density * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
            cv2.putText(
                vis,
                "Stereo Match Density (LR-Checked Coverage)",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (240, 245, 255),
                1,
                cv2.LINE_AA,
            )
            return vis

        if feed == "quad":
            tl = cv2.resize(self.render_feed("spatial_ai"), (320, 240))
            tr = cv2.resize(self.render_feed("depth"), (320, 240))
            bl = cv2.resize(self.render_feed("edges"), (320, 240))
            br = cv2.resize(self.render_feed("features"), (320, 240))
            quad = np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])])
            cv2.line(quad, (320, 0), (320, 480), (45, 58, 76), 1)
            cv2.line(quad, (0, 240), (640, 240), (45, 58, 76), 1)
            return quad

        return self._placeholder_frame(f"Unknown feed: {feed}")

    def mjpeg_generator(self, feed: str, target_fps: float = 12.0):
        interval = 1.0 / max(1.0, target_fps)
        while True:
            t0 = time.time()
            frame = self.render_feed(feed)
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                )
            elapsed = time.time() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)

    # ------------------------------------------------------------------
    # Interactive 3D Spatial Measurement & Virtual 3D Ruler
    # ------------------------------------------------------------------
    def measure_pixel(self, u_norm: float, v_norm: float) -> Dict[str, Any]:
        depth = self._read_frame("depth")
        with self._lock:
            K = self.intrinsics.copy() if self.intrinsics is not None else None
        if depth is None or K is None:
            return {"valid": False, "error": "Depth stream not ready yet"}

        h, w = depth.shape[:2]
        u = max(0, min(w - 1, int(round(u_norm * (w - 1)))))
        v = max(0, min(h - 1, int(round(v_norm * (h - 1)))))

        r = 3
        patch = depth[max(0, v - r) : min(h, v + r + 1), max(0, u - r) : min(w, u + r + 1)]
        valid_vals = patch[(patch > 80) & (patch < 15000)]
        if len(valid_vals) == 0:
            return {"valid": False, "u": u, "v": v, "error": "No valid stereo depth at this point"}

        z_mm = float(np.median(valid_vals))
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        x_mm = (u - cx) * z_mm / fx
        y_mm = -(v - cy) * z_mm / fy
        dist_mm = math.sqrt(x_mm * x_mm + y_mm * y_mm + z_mm * z_mm)

        return {
            "valid": True,
            "u": u,
            "v": v,
            "u_norm": round(u / (w - 1), 4),
            "v_norm": round(v / (h - 1), 4),
            "x_mm": round(x_mm, 1),
            "y_mm": round(y_mm, 1),
            "z_mm": round(z_mm, 1),
            "distance_mm": round(dist_mm, 1),
        }

    # ------------------------------------------------------------------
    # Instant Live 3D Point Cloud for Browser 3D Viewer
    # ------------------------------------------------------------------
    def get_live_point_cloud(
        self,
        min_mm: int = 250,
        max_mm: int = 2500,
        step: int = 3,
        fixed_center: bool = False,
    ) -> Dict[str, Any]:
        frames = self._read_frames(["rgb", "depth"])
        rgb, depth = frames["rgb"], frames["depth"]
        with self._lock:
            K = self.intrinsics.copy() if self.intrinsics is not None else None
        if rgb is None or depth is None or K is None:
            raise RuntimeError("RGB-D stream not ready yet.")

        step = max(2, min(8, int(step)))
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        h, w = depth.shape[:2]
        uu, vv = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
        d_sub = depth[::step, ::step].astype(np.float32)
        rgb_sub = cv2.cvtColor(rgb[::step, ::step], cv2.COLOR_BGR2RGB)

        mask = (d_sub >= min_mm) & (d_sub <= max_mm)
        z = d_sub[mask]
        if len(z) == 0:
            return {"count": 0, "points": [], "colors": [], "dimensions_mm": [0, 0, 0], "source": "live_rgbd"}

        x = (uu[mask] - cx) * z / fx
        y = -(vv[mask] - cy) * z / fy
        z_cam = -z

        pts = np.stack([x, y, z_cam], axis=-1)
        cols = rgb_sub[mask]

        if fixed_center:
            center = np.array([0.0, 0.0, -0.5 * (min_mm + max_mm)], dtype=np.float32)
        else:
            center = np.median(pts, axis=0)
        pts_centered = pts - center

        max_pts = 10000 if fixed_center else 18000
        if len(pts_centered) > max_pts:
            idx = np.linspace(0, len(pts_centered) - 1, max_pts, dtype=np.int32)
            pts_centered = pts_centered[idx]
            cols = cols[idx]

        extents = pts_centered.max(axis=0) - pts_centered.min(axis=0)
        return {
            "count": int(len(pts_centered)),
            "points": np.round(pts_centered, 1).flatten().tolist(),
            "colors": cols.astype(np.uint8).flatten().tolist(),
            "dimensions_mm": [round(float(e), 1) for e in extents],
            "source": "live_stream" if fixed_center else "live_rgbd",
        }

    def export_live_ply_bytes(
        self, min_mm: int = 200, max_mm: int = 2500, step: int = 1
    ) -> Tuple[bytes, int]:
        """Generate a full-resolution binary-little-endian colored .PLY point cloud from the live RGB-D frame."""
        frames = self._read_frames(["rgb", "depth"])
        rgb, depth = frames["rgb"], frames["depth"]
        with self._lock:
            K = self.intrinsics.copy() if self.intrinsics is not None else None
        if rgb is None or depth is None or K is None:
            raise RuntimeError("RGB-D stream not ready yet.")

        step = max(1, min(4, int(step)))
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        h, w = depth.shape[:2]
        uu, vv = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
        d_sub = depth[::step, ::step].astype(np.float32)
        rgb_sub = cv2.cvtColor(rgb[::step, ::step], cv2.COLOR_BGR2RGB)

        mask = (d_sub >= min_mm) & (d_sub <= max_mm)
        z = d_sub[mask]
        count = int(len(z))
        if count == 0:
            raise RuntimeError(f"No valid 3D points found between {min_mm} mm and {max_mm} mm.")

        x = (uu[mask] - cx) * z / fx
        y = -(vv[mask] - cy) * z / fy
        z_cam = -z
        cols = rgb_sub[mask]

        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "comment Generated by Luxonis OAK-D Lite Web Studio (units: mm)\n"
            f"element vertex {count}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")

        vertex_dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ]
        )
        verts = np.empty(count, dtype=vertex_dtype)
        verts["x"] = x
        verts["y"] = y
        verts["z"] = z_cam
        verts["red"] = cols[:, 0]
        verts["green"] = cols[:, 1]
        verts["blue"] = cols[:, 2]

        return header + verts.tobytes(), count

    # ------------------------------------------------------------------
    # Multi-Frame 3D Object Scanner (Open3D Poisson -> STL / OBJ / PLY)
    # ------------------------------------------------------------------
    def start_3d_scan(
        self,
        model_name: str = "web_scan",
        num_frames: int = 12,
        min_dist_mm: int = 250,
        max_dist_mm: int = 1200,
    ) -> Dict[str, Any]:
        with self._scan_lock:
            if self.scan_job["running"]:
                return dict(self.scan_job)
            safe_name = "".join(c for c in model_name if c.isalnum() or c in ("-", "_")).strip()
            if not safe_name:
                safe_name = f"scan_{datetime.now().strftime('%H%M%S')}"
            self.scan_job = {
                "running": True,
                "progress": 5,
                "stage": "capturing",
                "message": f"Capturing {num_frames} aligned RGB-D frames...",
                "result": None,
                "error": None,
            }

        t = threading.Thread(
            target=self._run_3d_scan_worker,
            args=(safe_name, max(4, min(30, int(num_frames))), int(min_dist_mm), int(max_dist_mm)),
            daemon=True,
        )
        t.start()
        return dict(self.scan_job)

    def _run_3d_scan_worker(self, model_name: str, num_frames: int, min_dist_mm: int, max_dist_mm: int):
        try:
            import open3d as o3d

            with self._lock:
                if self.state != "streaming" or self.intrinsics is None:
                    raise RuntimeError("OAK-D Lite is not streaming yet.")
                K = self.intrinsics.copy()

            fx, fy = float(K[0, 0]), float(K[1, 1])
            cx, cy = float(K[0, 2]), float(K[1, 2])

            depth_frames = []
            last_rgb = None
            last_seq = -1

            deadline = time.time() + 18.0
            while len(depth_frames) < num_frames and time.time() < deadline:
                with self._lock:
                    seq = self._frame_seq["depth"]
                if seq != last_seq and seq > 0:
                    frames = self._read_frames(["rgb", "depth"])
                    if frames["depth"] is not None and frames["rgb"] is not None:
                        depth_frames.append(frames["depth"].astype(np.float32))
                        last_rgb = frames["rgb"]
                        last_seq = seq
                with self._scan_lock:
                    pct = 5 + int(35 * len(depth_frames) / num_frames)
                    self.scan_job["progress"] = pct
                    self.scan_job["message"] = f"Captured frame {len(depth_frames)}/{num_frames}..."
                time.sleep(0.06)

            if len(depth_frames) < 3 or last_rgb is None:
                raise RuntimeError("Timed out capturing aligned RGB-D frames.")

            with self._scan_lock:
                self.scan_job["progress"] = 45
                self.scan_job["stage"] = "pointcloud"
                self.scan_job["message"] = "Averaging depth & building metric 3D point cloud..."

            depth_stack = np.stack(depth_frames, axis=0)
            valid_mask = (depth_stack >= min_dist_mm) & (depth_stack <= max_dist_mm)
            valid_counts = np.sum(valid_mask, axis=0)
            with np.errstate(invalid="ignore"):
                depth_clean = np.where(
                    valid_counts >= 3,
                    np.sum(np.where(valid_mask, depth_stack, 0), axis=0) / np.maximum(valid_counts, 1),
                    0,
                )

            rgb_rgb = cv2.cvtColor(last_rgb, cv2.COLOR_BGR2RGB)
            cv2.imwrite(os.path.join(self.scan_output_dir, f"{model_name}_preview.jpg"), last_rgb)

            uu, vv = np.meshgrid(np.arange(640), np.arange(480))
            in_range = depth_clean > 0
            z_vals = depth_clean[in_range]
            if len(z_vals) < 150:
                raise RuntimeError(
                    f"Only {len(z_vals)} valid points in range {min_dist_mm}-{max_dist_mm}mm. "
                    "Adjust distance range or bring object closer."
                )

            x_vals = (uu[in_range] - cx) * z_vals / fx
            y_vals = (vv[in_range] - cy) * z_vals / fy
            points = np.stack([x_vals, -y_vals, -z_vals], axis=-1)
            colors = rgb_rgb[in_range].astype(np.float64) / 255.0

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd.colors = o3d.utility.Vector3dVector(colors)

            with self._scan_lock:
                self.scan_job["progress"] = 60
                self.scan_job["stage"] = "filtering"
                self.scan_job["message"] = "Removing statistical outliers & estimating normals..."

            pcd_filtered, _ = pcd.remove_statistical_outlier(nb_neighbors=25, std_ratio=1.2)
            pcd_filtered.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=20.0, max_nn=30)
            )
            pcd_filtered.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

            ply_path = os.path.join(self.scan_output_dir, f"{model_name}.ply")
            o3d.io.write_point_cloud(ply_path, pcd_filtered)

            with self._scan_lock:
                self.scan_job["progress"] = 75
                self.scan_job["stage"] = "poisson"
                self.scan_job["message"] = "Running Open3D Poisson watertight surface reconstruction..."

            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd_filtered, depth=7
            )
            densities = np.asarray(densities)
            mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.15))
            mesh.compute_vertex_normals()
            mesh.compute_triangle_normals()
            mesh.translate(-mesh.get_center())

            stl_path = os.path.join(self.scan_output_dir, f"{model_name}.stl")
            obj_path = os.path.join(self.scan_output_dir, f"{model_name}.obj")
            o3d.io.write_triangle_mesh(stl_path, mesh)
            o3d.io.write_triangle_mesh(obj_path, mesh)

            dims = mesh.get_axis_aligned_bounding_box().get_extent()
            result = {
                "name": model_name,
                "vertices": int(len(mesh.vertices)),
                "triangles": int(len(mesh.triangles)),
                "points": int(len(pcd_filtered.points)),
                "dimensions_mm": [round(float(d), 1) for d in dims],
                "files": {
                    "stl": f"{model_name}.stl",
                    "obj": f"{model_name}.obj",
                    "ply": f"{model_name}.ply",
                    "preview": f"{model_name}_preview.jpg",
                },
            }
            with self._scan_lock:
                self.scan_job = {
                    "running": False,
                    "progress": 100,
                    "stage": "complete",
                    "message": f"Scan '{model_name}' exported ({len(mesh.triangles):,} triangles)!",
                    "result": result,
                    "error": None,
                }
        except Exception as exc:
            with self._scan_lock:
                self.scan_job = {
                    "running": False,
                    "progress": 0,
                    "stage": "error",
                    "message": str(exc),
                    "result": None,
                    "error": str(exc),
                }

    # ------------------------------------------------------------------
    # Saved Scans Library & 3D Preview Loader
    # ------------------------------------------------------------------
    def list_scans(self) -> List[Dict[str, Any]]:
        models: Dict[str, Dict[str, Any]] = {}
        if not os.path.isdir(self.scan_output_dir):
            return []
        for fname in sorted(os.listdir(self.scan_output_dir)):
            full = os.path.join(self.scan_output_dir, fname)
            if not os.path.isfile(full):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext not in (".stl", ".obj", ".ply"):
                continue
            base = os.path.splitext(fname)[0]
            if base not in models:
                models[base] = {
                    "name": base,
                    "files": {},
                    "mtime": os.path.getmtime(full),
                }
            models[base]["files"][ext[1:]] = {
                "filename": fname,
                "size_kb": round(os.path.getsize(full) / 1024.0, 1),
            }
            models[base]["mtime"] = max(models[base]["mtime"], os.path.getmtime(full))

        return sorted(models.values(), key=lambda m: m["mtime"], reverse=True)

    def load_scan_preview_points(self, model_name: str, max_points: int = 18000) -> Dict[str, Any]:
        import open3d as o3d

        safe = os.path.basename(model_name)
        ply_path = os.path.join(self.scan_output_dir, f"{safe}.ply")
        stl_path = os.path.join(self.scan_output_dir, f"{safe}.stl")

        if os.path.isfile(ply_path):
            pcd = o3d.io.read_point_cloud(ply_path)
            pts = np.asarray(pcd.points, dtype=np.float32)
            if pcd.has_colors():
                cols = (np.asarray(pcd.colors) * 255.0).clip(0, 255).astype(np.uint8)
            else:
                cols = np.full((len(pts), 3), (90, 215, 225), dtype=np.uint8)
        elif os.path.isfile(stl_path):
            mesh = o3d.io.read_triangle_mesh(stl_path)
            pts = np.asarray(mesh.vertices, dtype=np.float32)
            cols = np.full((len(pts), 3), (90, 215, 225), dtype=np.uint8)
        else:
            raise FileNotFoundError(f"Model '{safe}' not found in {self.scan_output_dir}")

        if len(pts) == 0:
            return {"count": 0, "points": [], "colors": [], "dimensions_mm": [0, 0, 0], "source": safe}

        center = np.median(pts, axis=0)
        pts = pts - center
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points, dtype=np.int32)
            pts = pts[idx]
            cols = cols[idx]

        extents = pts.max(axis=0) - pts.min(axis=0)
        return {
            "count": int(len(pts)),
            "points": np.round(pts, 1).flatten().tolist(),
            "colors": cols.flatten().tolist(),
            "dimensions_mm": [round(float(e), 1) for e in extents],
            "source": safe,
        }

    # ------------------------------------------------------------------
    # Multi-Channel Snapshot Capture
    # ------------------------------------------------------------------
    def capture_snapshot(self) -> Dict[str, Any]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved = {}
        for feed in ("spatial_ai", "rgb", "depth", "edges", "features", "anaglyph"):
            img = self.render_feed(feed)
            fname = f"snap_{ts}_{feed}.jpg"
            cv2.imwrite(os.path.join(self.snapshot_dir, fname), img)
            saved[feed] = fname
        return {"timestamp": ts, "files": saved}
