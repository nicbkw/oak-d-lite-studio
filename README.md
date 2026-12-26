# Luxonis OAK-D Lite — Spatial AI Web Studio, 3D Scanner & Test Suite

A Python + Flask toolkit for the **Luxonis OAK-D Lite** edge AI stereo camera, featuring:
* **Interactive Web Studio** (`web_server.py`) with 12 live MJPEG feeds, on-chip Spatial AI (YOLOv6-Nano), 3D click-to-measure & virtual ruler, live 3D point cloud streaming/export, hardware camera ISP controls, background 3D scanning, and VPU telemetry.
* **Standalone CLI 3D Scanner** (`scan_object.py`) for multi-frame RGB-D capture and watertight Poisson surface reconstruction (`.stl`, `.obj`, `.ply`).
* **Offline & Hardware Test Suites** (`tests/test_web_and_manager.py` and `tests/test_oak.py`).

---

## 1. Environment Setup

The Python virtual environment (`.venv`) is configured with Python 3.11 and:
* **`depthai`** (`>=3.13.0`) – Luxonis DepthAI Core API & Model Zoo
* **`Flask`** (`>=3.0.0`) – Web Studio HTTP & MJPEG streaming server
* **`open3d`** (`>=0.19.0`) – Point cloud processing, normal estimation, and Poisson surface reconstruction
* **`opencv-python`** (`>=4.8.0`) & **`numpy`** (`>=1.24.0`) – Image processing & 3D projection
* **`pytest`** (`>=7.0.0`) – Automated test framework

Activate the environment or invoke `.venv/bin/python3` directly:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Interactive Web Studio

Start the web server:
```bash
.venv/bin/python3 web_server.py --host 0.0.0.0 --port 8080
```
Then open **http://localhost:8080**.

### Architecture
* **`web_server.py`** – Flask HTTP & MJPEG server, REST endpoints, and graceful signal/shutdown cleanup.
* **`oak_manager.py`** – Thread-safe supervisor (`OakLiteManager`), frame rendering for all 12 feeds, 3D projection/measurement, live point cloud & `.ply` export, background Open3D Poisson scanner, and leak-free lazy `multiprocessing.shared_memory` lifecycle management.
* **`oak_worker.py`** – Isolated `spawn`-context worker subprocess that boots the OAK-D Lite into USB High-Speed mode before lazily importing `depthai` (keeping `libusb` fresh across disconnects/reconnects) and runs RGB + StereoDepth + `SpatialDetectionNetwork` (YOLOv6-Nano) + `FeatureTracker` + `SystemLogger` on the Myriad X VPU.
* **`templates/index.html`**, **`static/app.js`**, **`static/style.css`** – 5-tab browser UI:
  1. **Live Studio & 3D Measure**: 12 selectable streams (`spatial_ai`, `quad`, `blend`, `depth`, `disparity`, `rgb`, `edges`, `features`, `anaglyph`, `confidence`, `left`, `right`), split view, and click-to-probe 3D $(X, Y, Z)$ mm coordinates + 2-point 3D ruler.
  2. **VPU Vision & Stereo Lab**: Simultaneous Sobel edges, optical flow feature trails, stereo coverage map, and red-cyan 3D anaglyph.
  3. **Camera ISP Controls**: Live auto/manual exposure, ISO, white balance, brightness, contrast, saturation, sharpness, and luma/chroma denoise on the Sony IMX214 sensor.
  4. **3D Scanner & Viewer**: Interactive WebGL/canvas 3D point cloud viewer (live streaming or single capture), `.ply` download, background Poisson 3D mesh scanning (`.stl`/`.obj`/`.ply`), and saved scan library.
  5. **Hardware & Calibration**: Live chip temperatures, Leon CSS/MSS CPU & DDR/CMX memory telemetry, and factory intrinsics/baseline readouts.

### Key API Endpoints
| Endpoint | Method | Description |
| --- | --- | --- |
| `/stream/<feed>?fps=15` | `GET` | MJPEG stream for any of the 12 supported feeds |
| `/api/status` | `GET` | Lifecycle state, FPS, VPU telemetry, filtered detections, settings, scan status |
| `/api/calibration` | `GET` | Hardware diagnostics & factory camera intrinsics |
| `/api/settings` | `GET/POST` | Colormap, depth min/max, blend alpha, AI confidence, edge style, feature trails |
| `/api/camera_control` | `POST` | Live IMX214 ISP exposure/WB/image adjustments |
| `/api/measure` | `POST` | Calibrated 3D $(X, Y, Z)$ mm probe & optional 3D ruler distance |
| `/api/pointcloud/live` | `GET` | Live subsampled 3D RGB-D point cloud JSON |
| `/api/pointcloud/live.ply` | `GET` | Binary little-endian colored `.ply` point cloud download |
| `/api/scan/start`, `/api/scan/status`, `/api/scans` | `POST/GET` | Trigger & monitor background Poisson 3D scans and list/preview saved models |
| `/api/snapshot` | `POST` | Save a 6-channel JPEG snapshot bundle to `snapshots/` |
| `/api/reconnect` | `POST` | Restart the isolated USB hardware worker |

---

## 3. CLI 3D Scanner (to STL / OBJ / PLY)

Scan an object directly from the command line without running the web server:
```bash
./scan_object.py --min-dist 300 --max-dist 800 --name my_scanned_object
```

### CLI Options
* `--min-dist <mm>`: Minimum depth threshold in mm (default: `250`).
* `--max-dist <mm>`: Maximum depth threshold in mm (default: `1200`).
* `--frames <int>`: Number of aligned depth exposures to temporally average (default: `12`).
* `--outdir <dir>`: Target folder for exported files (default: `scan_output`).
* `--name <string>`: Base filename for exported `.stl`, `.obj`, and `.ply` files (default: `scan_model`).

---

## 4. Test Suites

### Offline Unit & Flask API Tests (no camera required)
Verifies shared memory lifecycle & cleanup, settings validation, all 12 rendered feeds, 3D pinhole projection & ruler math, live point cloud & binary `.ply` export, snapshot/scan library helpers, and Flask HTTP routes:
```bash
PYTHONPATH=. .venv/bin/pytest -v tests/test_web_and_manager.py
```

### Hardware Integration Test Suite (requires OAK-D Lite over USB)
Verifies USB High-Speed boot, sensor diagnostics (IMX214 + dual OV7251), live multi-camera + StereoDepth streaming, and writes sample frames to `test_output/`:
```bash
./run_tests.py
# or
PYTHONPATH=. .venv/bin/pytest -v -s tests/test_oak.py
```

---

## 5. Project Structure
```
.
├── web_server.py                # Flask web studio & REST/MJPEG API
├── oak_manager.py               # Supervisor, frame renderer, 3D tools & shm lifecycle
├── oak_worker.py                # Isolated spawn DepthAI VPU pipeline subprocess
├── oak_device.py                # USB High-Speed boot helper & hardware diagnostics
├── scan_object.py               # Standalone CLI RGB-D to STL/OBJ/PLY scanner
├── run_tests.py                 # Hardware test runner
├── templates/index.html         # Web Studio UI template
├── static/{app.js,style.css}    # Frontend logic, 3D point cloud viewer & styles
├── tests/
│   ├── test_web_and_manager.py  # Offline unit & Flask API tests
│   └── test_oak.py              # Physical OAK-D Lite hardware verification test
└── requirements.txt
```

---

## 6. License

Released under the [MIT License](LICENSE).
