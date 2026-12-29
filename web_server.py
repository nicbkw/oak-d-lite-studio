#!/usr/bin/env python3
"""
Luxonis OAK-D Lite Interactive Web Control, Telemetry & Companion Bridge Server.

Standalone local mode (serves bundled UI + API on one port):
    .venv/bin/python3 web_server.py --host 0.0.0.0 --port 8080

For connecting a hosted static frontend (GitHub Pages / Cloudflare Pages / Netlify),
prefer the dedicated companion bridge CLI:
    .venv/bin/python3 oak_bridge.py --frontend-url https://your-hosted-ui.example.com --open
"""

import argparse
import atexit
import hmac
import logging
import math
import os
import re
import signal
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlencode, urlparse

from flask import Flask, Response, jsonify, request, send_from_directory

from oak_manager import COLORMAPS, OakLiteManager
from oak_worker import DEFAULT_AI_MODEL

_TOKEN_QS_RE = re.compile(r"([?&]token=)[^&\s\"']+", re.IGNORECASE)


class RedactTokenLogFilter(logging.Filter):
    """Strip ?token=<value> from Werkzeug/Flask access log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if "token=" in msg.lower():
            record.msg = _TOKEN_QS_RE.sub(r"\1[REDACTED]", msg)
            record.args = ()
        return True


def install_log_redaction() -> None:
    werkzeug_logger = logging.getLogger("werkzeug")
    if not any(isinstance(f, RedactTokenLogFilter) for f in werkzeug_logger.filters):
        werkzeug_logger.addFilter(RedactTokenLogFilter())


_AUTH_FAILURES: Dict[str, deque] = defaultdict(deque)
_HEALTH_REQUESTS: Dict[str, deque] = defaultdict(deque)
_AUTH_LOCK = threading.Lock()
_MAX_FAILS = 10
_HEALTH_MAX_REQUESTS = 60
_WINDOW_SEC = 60.0


def warn_if_unauthenticated_wildcard(host: str, token: Optional[str]) -> None:
    if host in ("0.0.0.0", "::") and not token:
        print(
            "[SECURITY WARNING] Binding to "
            f"{host} WITHOUT --token authentication. "
            "Anyone who can reach this interface can access camera streams "
            "and controls. Pass --token <secret> on untrusted networks.",
            file=sys.stderr,
        )


def is_rate_limited(client_ip: str) -> bool:
    now = time.monotonic()
    with _AUTH_LOCK:
        dq = _AUTH_FAILURES.get(client_ip)
        if not dq:
            return False
        while dq and now - dq[0] > _WINDOW_SEC:
            dq.popleft()
        if not dq:
            _AUTH_FAILURES.pop(client_ip, None)
            return False
        return len(dq) >= _MAX_FAILS


def record_auth_failure(client_ip: str) -> None:
    now = time.monotonic()
    with _AUTH_LOCK:
        dq = _AUTH_FAILURES[client_ip]
        while dq and now - dq[0] > _WINDOW_SEC:
            dq.popleft()
        dq.append(now)


def clear_auth_failures(client_ip: str) -> None:
    with _AUTH_LOCK:
        _AUTH_FAILURES.pop(client_ip, None)


def is_health_rate_limited(client_ip: str) -> bool:
    now = time.monotonic()
    with _AUTH_LOCK:
        dq = _HEALTH_REQUESTS[client_ip]
        while dq and now - dq[0] > _WINDOW_SEC:
            dq.popleft()
        if len(dq) >= _HEALTH_MAX_REQUESTS:
            return True
        dq.append(now)
        return False


def reset_rate_limits() -> None:
    with _AUTH_LOCK:
        _AUTH_FAILURES.clear()
        _HEALTH_REQUESTS.clear()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
SCAN_DIR = os.path.join(BASE_DIR, "scan_output")
SNAP_DIR = os.path.join(BASE_DIR, "snapshots")

BRIDGE_SERVICE_NAME = "oak-d-lite-bridge"
BRIDGE_VERSION = "1.0.0"

app = Flask(
    __name__,
    static_folder=FRONTEND_DIR,
    static_url_path="/static",
)
manager = OakLiteManager(scan_output_dir=SCAN_DIR, snapshot_dir=SNAP_DIR)

bridge_config: Dict[str, Any] = {
    "mode": "standalone",
    "token": None,
    "allow_origins": [],
    "serve_ui": True,
    "frontend_url": None,
}

VALID_FEEDS = {
    "spatial_ai",
    "rgb",
    "depth",
    "disparity",
    "blend",
    "left",
    "right",
    "anaglyph",
    "edges",
    "features",
    "confidence",
    "quad",
}


def extract_origin(url: str) -> Optional[str]:
    """Extract normalized scheme://host[:port] origin from a URL."""
    raw = (url or "").strip()
    if not raw:
        return None
    if raw == "*":
        return "*"
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")


def is_loopback_origin(origin: str) -> bool:
    """Return True if origin is http(s) on localhost, 127.0.0.1, ::1, or Crostini *.linux.test."""
    parsed = urlparse(origin or "")
    host = (parsed.hostname or "").lower()
    return parsed.scheme in ("http", "https") and (
        host in ("localhost", "127.0.0.1", "::1") or host.endswith(".linux.test")
    )


def normalize_allow_origins(origins: Optional[Iterable[str]]) -> List[str]:
    normalized: List[str] = []
    for item in origins or []:
        for part in str(item).split(","):
            origin = extract_origin(part)
            if origin and origin not in normalized:
                normalized.append(origin)
    return normalized


def configure_bridge(
    *,
    mode: str = "standalone",
    token: Optional[str] = None,
    allow_origins: Optional[Iterable[str]] = None,
    serve_ui: bool = True,
    frontend_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Update runtime bridge security, CORS, and UI serving settings."""
    origins = normalize_allow_origins(allow_origins)
    if frontend_url:
        fe_origin = extract_origin(frontend_url)
        if fe_origin and fe_origin not in origins:
            origins.append(fe_origin)

    bridge_config["mode"] = mode
    bridge_config["token"] = (token or "").strip() or None
    bridge_config["allow_origins"] = origins
    bridge_config["serve_ui"] = bool(serve_ui)
    bridge_config["frontend_url"] = (frontend_url or "").strip() or None
    return dict(bridge_config)


def build_launch_url(
    frontend_url: str, bridge_url: str, token: Optional[str] = None
) -> str:
    """
    Construct a click-to-open hosted frontend URL using a URL hash fragment (#)
    so the pairing token is never transmitted to the static hosting server.
    """
    base = frontend_url.split("#", 1)[0]
    params = {"bridge": bridge_url.rstrip("/")}
    if token:
        params["token"] = token
    return f"{base}#{urlencode(params)}"


def is_origin_allowed(origin: Optional[str]) -> bool:
    if not origin:
        return False
    allowed = bridge_config.get("allow_origins") or []
    if "*" in allowed:
        return True
    if is_loopback_origin(origin):
        return True
    if origin in allowed:
        return True
    # When a pairing token is active and no explicit origin allowlist was set,
    # permit CORS from any hosted frontend origin because every sensitive route
    # requires the secret pairing token.
    if not allowed and bridge_config.get("token"):
        return True
    return False


def _extract_request_token() -> Optional[str]:
    header_tok = request.headers.get("X-Bridge-Token")
    if header_tok:
        return header_tok.strip()
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    query_tok = request.args.get("token")
    if query_tok:
        return query_tok.strip()
    return None


def _is_request_authenticated() -> bool:
    expected = bridge_config.get("token")
    if not expected:
        return True
    provided = _extract_request_token()
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)


def _is_protected_path(path: str) -> bool:
    if path == "/api/health":
        return False
    return (
        path.startswith("/api/")
        or path.startswith("/stream/")
        or path.startswith("/downloads/")
    )


@app.before_request
def _bridge_before_request():
    origin = request.headers.get("Origin")

    # Handle CORS & Chrome Private Network Access (PNA) preflight requests
    if request.method == "OPTIONS":
        if origin and not is_origin_allowed(origin):
            return jsonify({"ok": False, "error": "Origin not allowed"}), 403
        return Response("", status=204)

    # Reject disallowed cross-origin API calls early
    if origin and _is_protected_path(request.path) and not is_origin_allowed(origin):
        return jsonify({"ok": False, "error": "Origin not allowed"}), 403

    client_ip = request.remote_addr or "unknown"

    # Cap /api/health request rate and prevent token-oracle brute forcing
    if request.path == "/api/health":
        if is_health_rate_limited(client_ip):
            return jsonify({"ok": False, "error": "Too many requests"}), 429
        if bridge_config.get("token") and _extract_request_token() is not None:
            if is_rate_limited(client_ip):
                return (
                    jsonify({"ok": False, "error": "Too many failed auth attempts"}),
                    429,
                )
            if not _is_request_authenticated():
                record_auth_failure(client_ip)
            else:
                clear_auth_failures(client_ip)
        return None

    # Enforce pairing token and per-IP failure rate limiting on protected endpoints
    if _is_protected_path(request.path) and bridge_config.get("token"):
        if is_rate_limited(client_ip):
            return (
                jsonify({"ok": False, "error": "Too many failed auth attempts"}),
                429,
            )
        if not _is_request_authenticated():
            record_auth_failure(client_ip)
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "Unauthorized: valid bridge pairing token required",
                        "auth_required": True,
                    }
                ),
                401,
            )
        clear_auth_failures(client_ip)


@app.after_request
def _bridge_after_request(response: Response) -> Response:
    origin = request.headers.get("Origin")
    if origin and is_origin_allowed(origin):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = (
            "Content-Type, Authorization, X-Bridge-Token"
        )
        response.headers["Access-Control-Expose-Headers"] = (
            "X-Point-Count, Content-Disposition"
        )
        response.headers["Access-Control-Max-Age"] = "600"
        response.headers["Access-Control-Allow-Private-Network"] = "true"

    if request.path.startswith("/stream/") or request.path.startswith("/downloads/"):
        response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"

    if request.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")

    return response


@app.route("/")
def index():
    if bridge_config.get("serve_ui", True):
        return send_from_directory(FRONTEND_DIR, "index.html")
    return jsonify(
        {
            "ok": True,
            "service": BRIDGE_SERVICE_NAME,
            "version": BRIDGE_VERSION,
            "mode": bridge_config["mode"],
            "auth_required": bool(bridge_config.get("token")),
            "frontend_url": bridge_config.get("frontend_url"),
            "health_endpoint": "/api/health",
        }
    )


@app.route("/app.js")
def frontend_js():
    if not bridge_config.get("serve_ui", True):
        return jsonify({"error": "UI disabled in API-only bridge mode"}), 404
    return send_from_directory(FRONTEND_DIR, "app.js")


@app.route("/style.css")
def frontend_css():
    if not bridge_config.get("serve_ui", True):
        return jsonify({"error": "UI disabled in API-only bridge mode"}), 404
    return send_from_directory(FRONTEND_DIR, "style.css")


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "ok": True,
            "service": BRIDGE_SERVICE_NAME,
            "version": BRIDGE_VERSION,
            "mode": bridge_config["mode"],
            "auth_required": bool(bridge_config.get("token")),
            "authenticated": _is_request_authenticated(),
            "colormaps": list(COLORMAPS.keys()),
        }
    )


@app.route("/stream/<feed>")
def stream_feed(feed: str):
    if feed not in VALID_FEEDS:
        return jsonify({"error": f"Unknown feed '{feed}'"}), 404
    fps = float(request.args.get("fps", 15))
    fps = max(2.0, min(20.0, fps))
    return Response(
        manager.mjpeg_generator(feed, target_fps=fps),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/status")
def api_status():
    return jsonify(manager.get_status())


@app.route("/api/calibration")
def api_calibration():
    return jsonify(manager.get_calibration())


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        return jsonify(manager.update_settings(data))
    return jsonify(manager.get_status()["settings"])


@app.route("/api/model", methods=["GET", "POST"])
def api_model():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        model_spec = str(data.get("model", "")).strip()
        try:
            info = manager.set_ai_model(model_spec)
            return jsonify({"ok": True, **info})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, **manager.get_model_info()})


@app.route("/api/camera_control", methods=["POST"])
def api_camera_control():
    data = request.get_json(silent=True) or {}
    try:
        state = manager.apply_camera_control(data)
        return jsonify({"ok": True, "camera_control": state})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/measure", methods=["POST"])
def api_measure():
    data = request.get_json(silent=True) or {}
    u = float(data.get("u", 0.5))
    v = float(data.get("v", 0.5))
    pt = manager.measure_pixel(u, v)

    # Optional 3D ruler distance against a reference point
    ref = data.get("ref")
    if pt.get("valid") and isinstance(ref, dict) and ref.get("valid"):
        dx = pt["x_mm"] - float(ref["x_mm"])
        dy = pt["y_mm"] - float(ref["y_mm"])
        dz = pt["z_mm"] - float(ref["z_mm"])
        pt["ruler_mm"] = round(math.sqrt(dx * dx + dy * dy + dz * dz), 1)
    return jsonify(pt)


@app.route("/api/pointcloud/live")
def api_pointcloud_live():
    min_mm = int(request.args.get("min_mm", 250))
    max_mm = int(request.args.get("max_mm", 2500))
    step = int(request.args.get("step", 3))
    fixed_center = request.args.get("fixed_center", "0") in ("1", "true", "yes")
    try:
        data = manager.get_live_point_cloud(
            min_mm=min_mm, max_mm=max_mm, step=step, fixed_center=fixed_center
        )
        return jsonify({"ok": True, **data})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/api/pointcloud/live.ply")
def api_pointcloud_live_ply():
    min_mm = int(request.args.get("min_mm", 200))
    max_mm = int(request.args.get("max_mm", 2500))
    step = int(request.args.get("step", 1))
    try:
        ply_bytes, count = manager.export_live_ply_bytes(
            min_mm=min_mm, max_mm=max_mm, step=step
        )
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"oak_pointcloud_{ts}.ply"
        return Response(
            ply_bytes,
            mimetype="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{fname}"',
                "X-Point-Count": str(count),
            },
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/api/scan/start", methods=["POST"])
def api_scan_start():
    data = request.get_json(silent=True) or {}
    job = manager.start_3d_scan(
        model_name=str(data.get("name", "web_scan")),
        num_frames=int(data.get("frames", 12)),
        min_dist_mm=int(data.get("min_dist", 250)),
        max_dist_mm=int(data.get("max_dist", 1200)),
    )
    return jsonify(job)


@app.route("/api/scan/status")
def api_scan_status():
    return jsonify(manager.get_status()["scan_job"])


@app.route("/api/scans")
def api_scans_list():
    return jsonify({"scans": manager.list_scans()})


@app.route("/api/scans/<name>/preview")
def api_scan_preview(name: str):
    try:
        data = manager.load_scan_preview_points(name)
        return jsonify({"ok": True, **data})
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/downloads/scans/<path:filename>")
def download_scan(filename: str):
    return send_from_directory(SCAN_DIR, filename, as_attachment=True)


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot():
    try:
        res = manager.capture_snapshot()
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/downloads/snapshots/<path:filename>")
def download_snapshot(filename: str):
    return send_from_directory(SNAP_DIR, filename)


@app.route("/api/reconnect", methods=["POST"])
def api_reconnect():
    manager.reconnect()
    return jsonify({"ok": True, "message": "Reconnecting OAK-D Lite..."})


def run_server(host: str, port: int):
    """Start OakLiteManager, wire clean signal handlers, and run Flask."""
    atexit.register(manager.stop)

    def _handle_signal(signum, _frame):
        manager.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _handle_signal)

    install_log_redaction()
    warn_if_unauthenticated_wildcard(host, bridge_config.get("token"))
    manager.start()
    try:
        app.run(host=host, port=port, threaded=True, use_reloader=False)
    finally:
        manager.stop()


def main():
    parser = argparse.ArgumentParser(
        description="Luxonis OAK-D Lite Interactive Web Showcase & Control Server"
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="Bind port (default: 8080)"
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("OAK_BRIDGE_TOKEN"),
        help="Optional pairing token to require on API/stream routes",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="Allowed cross-origin frontend URL/origin (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OAK_AI_MODEL", DEFAULT_AI_MODEL),
        help=f"Spatial AI model Zoo slug or local RVC2 NNArchive path (default: {DEFAULT_AI_MODEL})",
    )
    parser.add_argument(
        "--api-only",
        action="store_true",
        help="Disable serving the local frontend UI at /",
    )
    args = parser.parse_args()

    try:
        manager.set_ai_model(args.model)
    except ValueError as exc:
        parser.error(str(exc))

    env_origins = os.environ.get("OAK_BRIDGE_ALLOW_ORIGINS", "")
    origins = list(args.allow_origin) + ([env_origins] if env_origins else [])
    cfg = configure_bridge(
        mode="bridge" if args.api_only else "standalone",
        token=args.token,
        allow_origins=origins,
        serve_ui=not args.api_only,
    )

    print("=" * 68)
    print("  Luxonis OAK-D Lite — Interactive Web Showcase & Control Server")
    print("=" * 68)
    print(f"  Listening on: http://{args.host}:{args.port}")
    print(f"  Local URL:    http://localhost:{args.port}")
    print(f"  AI Model:     {manager.ai_model}")
    if cfg["token"]:
        print(f"  Auth Token:   {cfg['token']}")
    if cfg["allow_origins"]:
        print(f"  CORS Origins: {', '.join(cfg['allow_origins'])}")
    print("=" * 68)

    run_server(args.host, args.port)


if __name__ == "__main__":
    main()
