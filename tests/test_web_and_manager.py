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
    web_server.app.config["TESTING"] = True
    try:
        yield web_server.app.test_client(), test_mgr
    finally:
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
