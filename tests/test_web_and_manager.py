"""
Offline unit & Flask API tests for OakLiteManager and web_server.
Runs without physical OAK-D Lite hardware attached.
"""

import math
import os
import struct
from collections import deque

import numpy as np
import pytest

import web_server
from oak_manager import OakLiteManager, COLORMAPS


def _populate_synthetic_stream(mgr: OakLiteManager):
    """Inject synthetic calibrated RGB-D + stereo frames, detections, and features."""
    mgr._ensure_shm()
    with mgr._shm_lock:
        # Color gradient RGB frame (BGR)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:, :, 0] = 40
        rgb[:, :, 1] = 120
        rgb[:, :, 2] = 200
        np.copyto(mgr._shm_arrays["rgb"], rgb)

        # Stereo mono frames with simple vertical stripes for edge/anaglyph checks
        mono = np.zeros((480, 640), dtype=np.uint8)
        mono[:, 200:440] = 180
        np.copyto(mgr._shm_arrays["left"], mono)
        np.copyto(mgr._shm_arrays["right"], np.roll(mono, -10, axis=1))

        # Constant 1000mm depth plane with a zero-depth border
        depth = np.full((480, 640), 1000, dtype=np.uint16)
        depth[:10, :] = 0
        np.copyto(mgr._shm_arrays["depth"], depth)

    with mgr._lock:
        mgr.state = "streaming"
        mgr.status_message = "Synthetic test stream"
        mgr.diagnostics = {"device_name": "OAK-D-LITE", "depthai_version": "3.13.0"}
        mgr.calibration = {"baseline_cm": 7.5}
        mgr.intrinsics = np.array(
            [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        mgr.class_names = ["person", "cup"]
        for k in mgr._frame_seq:
            mgr._frame_seq[k] = 1
        mgr._detections = [
            {
                "label_id": 0,
                "label": "person",
                "confidence": 0.85,
                "xmin": 0.2,
                "ymin": 0.2,
                "xmax": 0.6,
                "ymax": 0.8,
                "x_mm": 120.0,
                "y_mm": -40.0,
                "z_mm": 1000.0,
            },
            {
                "label_id": 1,
                "label": "cup",
                "confidence": 0.30,  # Below default 0.45 threshold
                "xmin": 0.1,
                "ymin": 0.1,
                "xmax": 0.2,
                "ymax": 0.2,
                "x_mm": -200.0,
                "y_mm": 50.0,
                "z_mm": 800.0,
            },
        ]
        mgr._feature_trails = {
            1: deque([(100.0, 120.0), (104.0, 122.0), (108.0, 125.0)], maxlen=12)
        }
        mgr._active_feature_count = 1


@pytest.fixture
def mgr(tmp_path):
    m = OakLiteManager(
        scan_output_dir=str(tmp_path / "scans"),
        snapshot_dir=str(tmp_path / "snapshots"),
    )
    yield m
    m.stop()


@pytest.fixture
def client(tmp_path, monkeypatch):
    test_mgr = OakLiteManager(
        scan_output_dir=str(tmp_path / "scans"),
        snapshot_dir=str(tmp_path / "snapshots"),
    )
    monkeypatch.setattr(web_server, "manager", test_mgr)
    monkeypatch.setattr(web_server, "SCAN_DIR", str(tmp_path / "scans"))
    monkeypatch.setattr(web_server, "SNAP_DIR", str(tmp_path / "snapshots"))
    web_server.configure_bridge(
        mode="standalone",
        token=None,
        allow_origins=[],
        serve_ui=True,
        frontend_url=None,
    )
    web_server.reset_rate_limits()
    web_server.app.config["TESTING"] = True
    try:
        yield web_server.app.test_client(), test_mgr
    finally:
        web_server.reset_rate_limits()
        web_server.configure_bridge(
            mode="standalone",
            token=None,
            allow_origins=[],
            serve_ui=True,
            frontend_url=None,
        )
        test_mgr.stop()


def test_shm_lazy_allocation_and_clean_unlink(mgr):
    # __init__ must NOT allocate any shared memory segments
    assert mgr._shms == {}
    assert mgr._shm_arrays == {}
    assert mgr._read_frame("rgb") is None

    mgr._ensure_shm()
    names = list(mgr._shm_names.values())
    assert len(names) == 4
    for name in names:
        assert os.path.exists(f"/dev/shm/{name}")

    # stop() must drop NumPy buffer views, close, and unlink every segment
    mgr.stop()
    assert mgr._shms == {}
    assert mgr._shm_arrays == {}
    for name in names:
        assert not os.path.exists(f"/dev/shm/{name}")

    # Idempotent second stop
    mgr.stop()


def test_settings_clamping_and_validation(mgr):
    updated = mgr.update_settings(
        {
            "colormap": "viridis",
            "depth_min_mm": 10,
            "depth_max_mm": 30,
            "blend_alpha": 1.8,
            "ai_confidence": 0.10,
            "show_ai_labels": False,
            "edge_style": "green",
            "feature_trails": 99,
        }
    )
    assert updated["colormap"] == "viridis"
    assert updated["depth_min_mm"] == 50
    assert updated["depth_max_mm"] == 200
    assert updated["blend_alpha"] == 1.0
    assert updated["ai_confidence"] == 0.25
    assert updated["show_ai_labels"] is False
    assert updated["edge_style"] == "green"
    assert updated["feature_trails"] == 30

    # Inverted min/max enforces max = min + 200
    inverted = mgr.update_settings({"depth_min_mm": 1000, "depth_max_mm": 900})
    assert inverted["depth_min_mm"] == 1000
    assert inverted["depth_max_mm"] == 1200

    # Invalid enum values are ignored
    after_invalid = mgr.update_settings({"colormap": "invalid_cmap", "edge_style": "neon_pink"})
    assert after_invalid["colormap"] == "viridis"
    assert after_invalid["edge_style"] == "green"


def test_render_all_feeds_placeholder_and_streaming(mgr):
    # Placeholder rendering when disconnected
    for feed in web_server.VALID_FEEDS:
        frame = mgr.render_feed(feed)
        assert frame.shape == (480, 640, 3)
        assert frame.dtype == np.uint8

    # Streaming rendering across all 12 feeds
    _populate_synthetic_stream(mgr)
    for feed in web_server.VALID_FEEDS:
        frame = mgr.render_feed(feed)
        assert frame.shape == (480, 640, 3)
        assert frame.dtype == np.uint8

    # Edge styles
    for style in ("cyan", "green", "gray"):
        mgr.update_settings({"edge_style": style})
        edge_frame = mgr.render_feed("edges")
        assert edge_frame.shape == (480, 640, 3)
        assert edge_frame.max() > 0


def test_measure_pixel_and_projection(mgr):
    # Before streaming
    res_unready = mgr.measure_pixel(0.5, 0.5)
    assert res_unready["valid"] is False

    _populate_synthetic_stream(mgr)

    # Center pixel: u=320, v=240 -> X≈0, Y≈0, Z=1000
    center = mgr.measure_pixel(320 / 639.0, 240 / 479.0)
    assert center["valid"] is True
    assert center["z_mm"] == 1000.0
    assert abs(center["x_mm"]) < 1.0
    assert abs(center["y_mm"]) < 1.0
    assert abs(center["distance_mm"] - 1000.0) < 1.0

    # Pixel shifted +100px in X at z=1000, fx=500 -> x_mm = +200.0
    shifted = mgr.measure_pixel(420 / 639.0, 240 / 479.0)
    assert shifted["valid"] is True
    assert abs(shifted["x_mm"] - 200.0) < 2.5

    # Zero-depth region at top edge -> invalid
    top_edge = mgr.measure_pixel(0.5, 0.0)
    assert top_edge["valid"] is False


def test_live_point_cloud_and_ply_export(mgr):
    with pytest.raises(RuntimeError):
        mgr.get_live_point_cloud()

    _populate_synthetic_stream(mgr)

    pc = mgr.get_live_point_cloud(min_mm=200, max_mm=2000, step=4, fixed_center=False)
    assert pc["count"] > 0
    assert len(pc["points"]) == pc["count"] * 3
    assert len(pc["colors"]) == pc["count"] * 3
    assert pc["source"] == "live_rgbd"

    pc_fixed = mgr.get_live_point_cloud(min_mm=200, max_mm=2000, step=4, fixed_center=True)
    assert pc_fixed["count"] > 0
    assert pc_fixed["source"] == "live_stream"

    ply_bytes, count = mgr.export_live_ply_bytes(min_mm=200, max_mm=2000, step=4)
    assert count > 0
    header_end = ply_bytes.index(b"end_header\n") + len(b"end_header\n")
    header = ply_bytes[:header_end].decode("ascii")
    assert f"element vertex {count}" in header
    # Each vertex = 3 float32 (12 bytes) + 3 uint8 (3 bytes) = 15 bytes
    assert len(ply_bytes) - header_end == count * 15
    x, y, z, r, g, b = struct.unpack("<fffBBB", ply_bytes[header_end : header_end + 15])
    assert z == pytest.approx(-1000.0)
    assert (r, g, b) == (200, 120, 40)  # BGR (40,120,200) -> RGB (200,120,40)


def test_snapshot_and_scan_library(mgr):
    _populate_synthetic_stream(mgr)
    snap = mgr.capture_snapshot()
    assert len(snap["files"]) == 6
    for fname in snap["files"].values():
        fpath = os.path.join(mgr.snapshot_dir, fname)
        assert os.path.isfile(fpath)
        assert os.path.getsize(fpath) > 0

    # Write a live PLY into scan_output_dir and verify list_scans & preview loader
    ply_bytes, _ = mgr.export_live_ply_bytes(min_mm=200, max_mm=2000, step=4)
    with open(os.path.join(mgr.scan_output_dir, "demo_box.ply"), "wb") as f:
        f.write(ply_bytes)

    scans = mgr.list_scans()
    assert len(scans) == 1
    assert scans[0]["name"] == "demo_box"
    assert "ply" in scans[0]["files"]

    preview = mgr.load_scan_preview_points("demo_box", max_points=500)
    assert preview["count"] == 500
    assert preview["source"] == "demo_box"

    with pytest.raises(FileNotFoundError):
        mgr.load_scan_preview_points("does_not_exist")


def test_flask_api_endpoints(client):
    c, test_mgr = client

    # Index HTML
    r = c.get("/")
    assert r.status_code == 200
    assert b"Luxonis OAK-D Lite" in r.data

    # Status & calibration
    r_status = c.get("/api/status")
    assert r_status.status_code == 200
    data = r_status.get_json()
    assert data["state"] == "initializing"
    assert "settings" in data

    r_cal = c.get("/api/calibration")
    assert r_cal.status_code == 200
    assert "ai_model" in r_cal.get_json()

    # Settings GET/POST
    r_set = c.post("/api/settings", json={"colormap": "inferno", "ai_confidence": 0.6})
    assert r_set.status_code == 200
    assert r_set.get_json()["colormap"] == "inferno"
    assert c.get("/api/settings").get_json()["ai_confidence"] == 0.6

    # Camera control rejected when not streaming
    r_ctrl = c.post("/api/camera_control", json={"brightness": 2})
    assert r_ctrl.status_code == 400
    assert r_ctrl.get_json()["ok"] is False

    # Unknown feed -> 404
    assert c.get("/stream/nonexistent").status_code == 404

    # Live pointcloud returns 503 when not streaming
    assert c.get("/api/pointcloud/live").status_code == 503
    assert c.get("/api/pointcloud/live.ply").status_code == 503

    # Populate synthetic streaming state
    _populate_synthetic_stream(test_mgr)

    # Detections filtered by ai_confidence=0.6 -> only "person" (0.85), not "cup" (0.30)
    dets = c.get("/api/status").get_json()["detections"]
    assert len(dets) == 1
    assert dets[0]["label"] == "person"

    # 3D measure + ruler distance
    p1 = c.post("/api/measure", json={"u": 320 / 639.0, "v": 240 / 479.0}).get_json()
    assert p1["valid"] is True
    p2 = c.post(
        "/api/measure", json={"u": 420 / 639.0, "v": 240 / 479.0, "ref": p1}
    ).get_json()
    assert p2["valid"] is True
    expected_dist = math.sqrt(
        (p2["x_mm"] - p1["x_mm"]) ** 2
        + (p2["y_mm"] - p1["y_mm"]) ** 2
        + (p2["z_mm"] - p1["z_mm"]) ** 2
    )
    assert p2["ruler_mm"] == pytest.approx(expected_dist, abs=0.2)

    # Live point cloud endpoints
    r_pc = c.get("/api/pointcloud/live?step=4")
    assert r_pc.status_code == 200
    assert r_pc.get_json()["ok"] is True

    r_ply = c.get("/api/pointcloud/live.ply?step=4")
    assert r_ply.status_code == 200
    assert r_ply.data.startswith(b"ply\n")

    # Snapshot + download
    r_snap = c.post("/api/snapshot")
    assert r_snap.status_code == 200
    snap_data = r_snap.get_json()
    assert snap_data["ok"] is True
    r_img = c.get(f"/downloads/snapshots/{snap_data['files']['rgb']}")
    assert r_img.status_code == 200
    assert r_img.data[:2] == b"\xff\xd8"

    # Scans list & missing preview
    assert c.get("/api/scans").get_json()["scans"] == []
    assert c.get("/api/scans/missing/preview").status_code == 404

    # MJPEG stream produces a valid JPEG frame
    with c.get("/stream/rgb?fps=15", buffered=False) as resp:
        assert resp.status_code == 200
        chunk = next(resp.response)
        assert b"Content-Type: image/jpeg" in chunk
        assert b"\xff\xd8" in chunk

    # Reconnect endpoint
    r_rec = c.post("/api/reconnect")
    assert r_rec.status_code == 200
    assert test_mgr.reconnect_count == 1


def test_static_frontend_has_no_template_syntax(client):
    c, _ = client

    r_idx = c.get("/")
    assert r_idx.status_code == 200
    html = r_idx.data.decode("utf-8")
    assert "{{" not in html
    assert "{%" not in html
    assert 'href="style.css"' in html
    assert 'src="app.js"' in html

    assert c.get("/style.css").status_code == 200
    assert c.get("/app.js").status_code == 200
    assert c.get("/static/app.js").status_code == 200

    r_health = c.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.get_json()
    assert h["ok"] is True
    assert h["service"] == "oak-d-lite-bridge"
    assert h["auth_required"] is False
    assert h["authenticated"] is True
    assert set(h["colormaps"]) == set(COLORMAPS.keys())


def test_companion_bridge_auth_cors_pna_and_launch_url(client):
    c, test_mgr = client
    _populate_synthetic_stream(test_mgr)

    hosted_origin = "https://oak-studio.example.com"
    hosted_url = f"{hosted_origin}/lite/"
    secret = "test-pairing-token-12345"

    web_server.configure_bridge(
        mode="bridge",
        token=secret,
        allow_origins=[],
        serve_ui=False,
        frontend_url=hosted_url,
    )

    # Launch URL uses hash fragment so token is never sent to static host
    launch = web_server.build_launch_url(hosted_url, "http://127.0.0.1:8765/", secret)
    assert launch.startswith(f"{hosted_url}#")
    assert "?" not in launch.split("#", 1)[0]
    assert "bridge=http%3A%2F%2F127.0.0.1%3A8765" in launch
    assert f"token={secret}" in launch

    # API-only bridge root returns JSON metadata, not HTML UI
    r_root = c.get("/")
    assert r_root.status_code == 200
    assert r_root.get_json()["service"] == "oak-d-lite-bridge"
    assert r_root.get_json()["auth_required"] is True
    assert c.get("/app.js").status_code == 404

    # Health endpoint is public and reports authentication state
    r_health_noauth = c.get("/api/health", headers={"Origin": hosted_origin})
    assert r_health_noauth.status_code == 200
    assert r_health_noauth.headers["Access-Control-Allow-Origin"] == hosted_origin
    assert r_health_noauth.headers["Access-Control-Allow-Private-Network"] == "true"
    assert r_health_noauth.get_json()["auth_required"] is True
    assert r_health_noauth.get_json()["authenticated"] is False

    r_health_auth = c.get(
        "/api/health",
        headers={"Origin": hosted_origin, "X-Bridge-Token": secret},
    )
    assert r_health_auth.status_code == 200
    assert r_health_auth.get_json()["authenticated"] is True

    # CORS + Chrome Private Network Access preflight
    r_opt = c.options(
        "/api/status",
        headers={
            "Origin": hosted_origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-Bridge-Token",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert r_opt.status_code == 204
    assert r_opt.headers["Access-Control-Allow-Origin"] == hosted_origin
    assert r_opt.headers["Access-Control-Allow-Private-Network"] == "true"
    assert "X-Bridge-Token" in r_opt.headers["Access-Control-Allow-Headers"]

    # Disallowed origin is rejected with 403 and no ACAO header
    r_evil_opt = c.options(
        "/api/status",
        headers={"Origin": "https://evil.example"},
    )
    assert r_evil_opt.status_code == 403
    assert "Access-Control-Allow-Origin" not in r_evil_opt.headers

    r_evil_get = c.get(
        "/api/status",
        headers={"Origin": "https://evil.example", "X-Bridge-Token": secret},
    )
    assert r_evil_get.status_code == 403

    # Missing or wrong token returns 401 (with CORS header so hosted UI can prompt)
    r_unauth = c.get("/api/status", headers={"Origin": hosted_origin})
    assert r_unauth.status_code == 401
    assert r_unauth.headers["Access-Control-Allow-Origin"] == hosted_origin

    r_wrong = c.get(
        "/api/status",
        headers={"Origin": hosted_origin, "X-Bridge-Token": "wrong-token"},
    )
    assert r_wrong.status_code == 401

    # Valid token works via X-Bridge-Token, Authorization: Bearer, and ?token=
    assert (
        c.get(
            "/api/status",
            headers={"Origin": hosted_origin, "X-Bridge-Token": secret},
        ).status_code
        == 200
    )
    assert (
        c.get(
            "/api/status",
            headers={"Origin": hosted_origin, "Authorization": f"Bearer {secret}"},
        ).status_code
        == 200
    )

    # Stream endpoint requires token and sets CORP: cross-origin for <img> tags
    assert c.get("/stream/rgb?fps=15").status_code == 401
    with c.get(f"/stream/rgb?fps=15&token={secret}", buffered=False) as resp:
        assert resp.status_code == 200
        assert resp.headers["Cross-Origin-Resource-Policy"] == "cross-origin"
        chunk = next(resp.response)
        assert b"Content-Type: image/jpeg" in chunk

    # Loopback and ChromeOS Crostini *.linux.test origins are always allowed
    for local_origin in ("http://localhost:5173", "http://penguin.linux.test:5173"):
        r_local = c.get(
            "/api/status",
            headers={"Origin": local_origin, "X-Bridge-Token": secret},
        )
        assert r_local.status_code == 200
        assert r_local.headers["Access-Control-Allow-Origin"] == local_origin


def test_companion_bridge_open_cors_when_token_active_without_allowlist(client):
    c, _ = client
    secret = "any-hosted-origin-token"
    web_server.configure_bridge(
        mode="bridge",
        token=secret,
        allow_origins=[],
        serve_ui=False,
        frontend_url=None,
    )

    any_origin = "https://custom-deploy.pages.dev"
    assert (
        c.options("/api/status", headers={"Origin": any_origin}).status_code == 204
    )
    assert (
        c.get("/api/status", headers={"Origin": any_origin}).status_code == 401
    )
    r_ok = c.get(
        "/api/status",
        headers={"Origin": any_origin, "X-Bridge-Token": secret},
    )
    assert r_ok.status_code == 200
    assert r_ok.headers["Access-Control-Allow-Origin"] == any_origin


def test_usb_device_node_diagnostics(tmp_path):
    import oak_device

    lsusb_unbooted = (
        "Bus 001 Device 010: ID 03e7:2485 Intel Movidius MyriadX\n"
        "Bus 001 Device 001: ID 1d6b:0002 Linux Foundation 2.0 root hub\n"
    )
    lsusb_booted = "Bus 001 Device 011: ID 03e7:f63b Intel Movidius VSC\n"

    usb_root = tmp_path / "usb"
    (usb_root / "001").mkdir(parents=True)

    # 1. No Movidius device
    st_none = oak_device.check_usb_device_status(
        lsusb_output="Bus 001 Device 001: ID 1d6b:0002 Linux Foundation 2.0 root hub\n",
        dev_usb_root=str(usb_root),
    )
    assert st_none["status"] == "not_found"
    assert st_none["attached"] is False

    # 2. Seen in lsusb, but /dev/bus/usb/001/010 is missing (Crostini dropped node)
    st_missing = oak_device.check_usb_device_status(
        lsusb_output=lsusb_unbooted,
        dev_usb_root=str(usb_root),
    )
    assert st_missing["status"] == "missing_node"
    assert st_missing["attached"] is True
    assert st_missing["booted"] is False
    assert "001/010" in st_missing["message"]

    # 3. Node exists and is accessible (booted)
    dev_node = usb_root / "001" / "011"
    dev_node.write_bytes(b"")
    os.chmod(dev_node, 0o660)
    st_ready = oak_device.check_usb_device_status(
        lsusb_output=lsusb_booted,
        dev_usb_root=str(usb_root),
    )
    assert st_ready["status"] == "ready"
    assert st_ready["booted"] is True

    # 4. Node exists but lacks R/W permission
    os.chmod(dev_node, 0o000)
    try:
        st_perm = oak_device.check_usb_device_status(
            lsusb_output=lsusb_booted,
            dev_usb_root=str(usb_root),
        )
        assert st_perm["status"] == "permission_denied"
    finally:
        os.chmod(dev_node, 0o660)


def test_worker_parent_death_guard_exits_if_orphaned():
    import signal
    import threading
    import oak_worker

    prev_handler = signal.getsignal(signal.SIGTERM)
    stop_ev = threading.Event()
    try:
        # Passing a non-matching parent PID simulates already being orphaned
        with pytest.raises(SystemExit):
            oak_worker._install_parent_death_guard(
                expected_ppid=999999999, stop_ev=stop_ev
            )
        assert stop_ev.is_set()
    finally:
        signal.signal(signal.SIGTERM, prev_handler)


def test_ai_model_switcher_api_and_validation(client, tmp_path):
    c, test_mgr = client

    # Default model info
    r_get = c.get("/api/model")
    assert r_get.status_code == 200
    info = r_get.get_json()
    assert info["ok"] is True
    assert info["model"] == "yolov6-nano"
    preset_ids = [p["id"] for p in info["presets"]]
    assert "yolov6-nano" in preset_ids
    assert "yolov10-nano" in preset_ids
    assert "mobilenet-ssd" in preset_ids

    # Switch to another Luxonis Model Zoo preset
    r_set = c.post("/api/model", json={"model": "yolov10-nano"})
    assert r_set.status_code == 200
    body = r_set.get_json()
    assert body["ok"] is True
    assert body["model"] == "yolov10-nano"
    assert body["changed"] is True
    assert test_mgr.reconnect_count == 1

    # Status and calibration reflect the switched model
    status = c.get("/api/status").get_json()
    assert status["ai_model"]["model"] == "yolov10-nano"
    cal = c.get("/api/calibration").get_json()
    assert "yolov10-nano" in cal["ai_model"]

    # Re-applying the same model is a no-op (no unnecessary reconnect)
    r_same = c.post("/api/model", json={"model": "yolov10-nano"})
    assert r_same.status_code == 200
    assert r_same.get_json()["changed"] is False
    assert test_mgr.reconnect_count == 1

    # Empty or invalid whitespace or nonexistent local archive returns 400
    assert c.post("/api/model", json={"model": ""}).status_code == 400
    assert c.post("/api/model", json={"model": "bad model"}).status_code == 400
    assert c.post("/api/model", json={"model": "/nonexistent/custom.rvc2.tar.xz"}).status_code == 400

    # Valid existing local NNArchive file path is accepted
    fake_archive = tmp_path / "custom.rvc2.tar.xz"
    fake_archive.write_bytes(b"fake-archive")
    r_local = c.post("/api/model", json={"model": str(fake_archive)})
    assert r_local.status_code == 200
    assert r_local.get_json()["model"] == str(fake_archive)
    assert test_mgr.reconnect_count == 2


def test_werkzeug_token_log_redaction():
    import logging

    werkzeug_logger = logging.getLogger("werkzeug")
    prev_filters = list(werkzeug_logger.filters)
    try:
        werkzeug_logger.filters[:] = [
            f for f in werkzeug_logger.filters
            if not isinstance(f, web_server.RedactTokenLogFilter)
        ]

        # Idempotent installation
        web_server.install_log_redaction()
        web_server.install_log_redaction()
        installed = [
            f for f in werkzeug_logger.filters
            if isinstance(f, web_server.RedactTokenLogFilter)
        ]
        assert len(installed) == 1
        log_filter = installed[0]

        # Werkzeug-style parameterized access log with &token=
        rec = logging.LogRecord(
            name="werkzeug",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg='%s - - [%s] "%s" %s %s',
            args=(
                "127.0.0.1",
                "29/Dec/2026 15:08:21",
                "GET /stream/spatial_ai?fps=15&token=secret192bitToken_ABC-123&extra=1 HTTP/1.1",
                200,
                "-",
            ),
            exc_info=None,
        )
        assert log_filter.filter(rec) is True
        rendered = rec.getMessage()
        assert "secret192bitToken_ABC-123" not in rendered
        assert "fps=15&token=[REDACTED]&extra=1" in rendered

        # Leading ?TOKEN= (case-insensitive)
        rec_qs = logging.LogRecord(
            name="werkzeug",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg='127.0.0.1 - - "GET /stream/rgb?TOKEN=my-secret-value HTTP/1.1" 200 -',
            args=(),
            exc_info=None,
        )
        assert log_filter.filter(rec_qs) is True
        rendered_qs = rec_qs.getMessage()
        assert "my-secret-value" not in rendered_qs
        assert "?TOKEN=[REDACTED] HTTP/1.1" in rendered_qs

        # Unrelated log messages are untouched
        rec_plain = logging.LogRecord(
            name="werkzeug",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg='127.0.0.1 - - "GET /api/health HTTP/1.1" %s -',
            args=(200,),
            exc_info=None,
        )
        assert log_filter.filter(rec_plain) is True
        assert rec_plain.getMessage() == '127.0.0.1 - - "GET /api/health HTTP/1.1" 200 -'

        # Malformed format args do not raise or drop the record
        rec_bad = logging.LogRecord(
            name="werkzeug",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="bad %d format",
            args=("not-an-int",),
            exc_info=None,
        )
        assert log_filter.filter(rec_bad) is True
    finally:
        werkzeug_logger.filters[:] = prev_filters


def test_warn_if_unauthenticated_wildcard(capsys):
    # Wildcard IPv4 and IPv6 without token emit warning to stderr
    for host in ("0.0.0.0", "::"):
        web_server.warn_if_unauthenticated_wildcard(host, None)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "[SECURITY WARNING]" in captured.err
        assert host in captured.err

    # Wildcard WITH token is silent
    web_server.warn_if_unauthenticated_wildcard("0.0.0.0", "secret-token")
    captured = capsys.readouterr()
    assert captured.err == ""

    # Loopback without token is silent
    web_server.warn_if_unauthenticated_wildcard("127.0.0.1", None)
    captured = capsys.readouterr()
    assert captured.err == ""


def test_auth_failure_rate_limiting_and_window_expiry(client, monkeypatch):
    c, _ = client
    secret = "rate-limit-test-token"
    web_server.configure_bridge(
        mode="bridge",
        token=secret,
        allow_origins=[],
        serve_ui=False,
        frontend_url=None,
    )

    fake_now = [1000.0]
    monkeypatch.setattr(web_server.time, "monotonic", lambda: fake_now[0])

    # Requests 1-10 with bad token return 401
    for i in range(10):
        r = c.get(
            "/api/status",
            headers={"X-Bridge-Token": "wrong"},
            environ_base={"REMOTE_ADDR": "192.168.1.50"},
        )
        assert r.status_code == 401, f"Request {i + 1} expected 401, got {r.status_code}"

    # Request 11 returns 429 (even with valid token until window expires)
    r11 = c.get(
        "/api/status",
        headers={"X-Bridge-Token": "wrong"},
        environ_base={"REMOTE_ADDR": "192.168.1.50"},
    )
    assert r11.status_code == 429
    assert "Too many failed auth attempts" in r11.get_json()["error"]

    r11_valid = c.get(
        "/api/status",
        headers={"X-Bridge-Token": secret},
        environ_base={"REMOTE_ADDR": "192.168.1.50"},
    )
    assert r11_valid.status_code == 429

    # A different client IP is unaffected
    r_other = c.get(
        "/api/status",
        headers={"X-Bridge-Token": secret},
        environ_base={"REMOTE_ADDR": "192.168.1.51"},
    )
    assert r_other.status_code == 200

    # Advancing time past the 60s window lifts the lockout and clears on valid auth
    fake_now[0] += web_server._WINDOW_SEC + 1.0
    r_after = c.get(
        "/api/status",
        headers={"X-Bridge-Token": secret},
        environ_base={"REMOTE_ADDR": "192.168.1.50"},
    )
    assert r_after.status_code == 200

    # Successful auth before reaching the limit resets the failure counter
    for _ in range(5):
        assert (
            c.get(
                "/api/status",
                headers={"X-Bridge-Token": "wrong"},
                environ_base={"REMOTE_ADDR": "192.168.1.52"},
            ).status_code
            == 401
        )
    assert (
        c.get(
            "/api/status",
            headers={"X-Bridge-Token": secret},
            environ_base={"REMOTE_ADDR": "192.168.1.52"},
        ).status_code
        == 200
    )
    for _ in range(9):
        assert (
            c.get(
                "/api/status",
                headers={"X-Bridge-Token": "wrong"},
                environ_base={"REMOTE_ADDR": "192.168.1.52"},
            ).status_code
            == 401
        )


def test_health_endpoint_rate_limit_and_token_oracle_guard(client, monkeypatch):
    c, _ = client
    secret = "health-guard-token"
    web_server.configure_bridge(
        mode="bridge",
        token=secret,
        allow_origins=[],
        serve_ui=False,
        frontend_url=None,
    )

    fake_now = [2000.0]
    monkeypatch.setattr(web_server.time, "monotonic", lambda: fake_now[0])

    # Brute-forcing tokens against /api/health trips auth rate limit on request 11
    for _ in range(10):
        r = c.get(
            "/api/health",
            headers={"X-Bridge-Token": "guess"},
            environ_base={"REMOTE_ADDR": "10.0.0.5"},
        )
        assert r.status_code == 200
        assert r.get_json()["authenticated"] is False

    r_blocked = c.get(
        "/api/health",
        headers={"X-Bridge-Token": "guess"},
        environ_base={"REMOTE_ADDR": "10.0.0.5"},
    )
    assert r_blocked.status_code == 429

    # Hammering /api/health without a token hits the per-IP health request cap
    for _ in range(web_server._HEALTH_MAX_REQUESTS):
        r = c.get("/api/health", environ_base={"REMOTE_ADDR": "10.0.0.6"})
        assert r.status_code == 200
    r_cap = c.get("/api/health", environ_base={"REMOTE_ADDR": "10.0.0.6"})
    assert r_cap.status_code == 429
