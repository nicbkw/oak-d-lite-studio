#!/usr/bin/env python3
"""
Luxonis OAK-D Lite Interactive Web Control & Telemetry Server.
Run with:
    .venv/bin/python3 web_server.py --host 0.0.0.0 --port 8080
"""

import os
import sys
import signal
import atexit
import argparse
import math
from datetime import datetime
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from oak_manager import OakLiteManager, COLORMAPS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCAN_DIR = os.path.join(BASE_DIR, "scan_output")
SNAP_DIR = os.path.join(BASE_DIR, "snapshots")

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
manager = OakLiteManager(scan_output_dir=SCAN_DIR, snapshot_dir=SNAP_DIR)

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


@app.route("/")
def index():
    return render_template("index.html", colormaps=list(COLORMAPS.keys()))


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


def main():
    parser = argparse.ArgumentParser(description="Luxonis OAK-D Lite Web Showcase Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()

    atexit.register(manager.stop)

    def _handle_signal(signum, _frame):
        manager.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    manager.start()

    print("=" * 64)
    print("  Luxonis OAK-D Lite — Interactive Web Showcase & Control Server")
    print("=" * 64)
    print(f"  Listening on: http://{args.host}:{args.port}")
    print(f"  Local URL:    http://localhost:{args.port}")
    print("=" * 64)

    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        manager.stop()


if __name__ == "__main__":
    main()
