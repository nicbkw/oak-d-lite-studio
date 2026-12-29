# Luxonis OAK-D Lite — Spatial AI Web Studio, Hosted Companion Bridge & 3D Scanner

A Python + Flask toolkit for the **Luxonis OAK-D Lite** edge AI stereo camera, featuring:
* **Zero-Build Static Web Frontend (`frontend/`)** — pure HTML/CSS/JS that deploys directly to GitHub Pages, Cloudflare Pages, Netlify, Vercel, or S3 and pairs securely with a local companion bridge (`oak_bridge.py`).
* **Local Companion Bridge (`oak_bridge.py`)** — hardware bridge with CORS, Chrome Private Network Access (PNA) headers, pairing-token authentication, ChromeOS Crostini auto-detection, and one-click `#bridge=...&token=...` browser pairing.
* **Live Spatial AI Model Switcher** — switch between verified RVC2 Luxonis Model Zoo detectors (`yolov6-nano`, `yolov10-nano`, `mobilenet-ssd`, `ppe-detection`, `license-plate-detection`, `qrdet`), custom HubAI slugs, or local `.rvc2.tar.xz` `NNArchive` files from the UI or `--model` CLI flag.
* **Standalone Local Web Studio (`web_server.py`)** — serves the same `frontend/` UI and all 12 live MJPEG feeds, 3D click-to-measure & virtual ruler, live 3D point cloud streaming/export, hardware IMX214 camera ISP controls, background 3D Poisson scanning, and Myriad X VPU telemetry on a single port.
* **Standalone CLI 3D Scanner (`scan_object.py`)** — multi-frame RGB-D capture and watertight Poisson surface reconstruction (`.stl`, `.obj`, `.ply`).
* **Offline & Hardware Test Suites** (`tests/test_web_and_manager.py` and `tests/test_oak.py`).

---

## 1. Installation

### System Prerequisites (Linux / Debian / ChromeOS Crostini)
Install Python 3.11+, virtual environment support, `usbutils` (`lsusb`), and `libusb`:
```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip usbutils libusb-1.0-0
```

On **standard Linux desktops** (non-Crostini), install udev rules so your user can access the Movidius USB device without `sudo`:
```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```
*(Then unplug and replug the OAK-D Lite.)*

### Python Virtual Environment & Dependencies
Clone the repo, create `.venv`, and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Key Python packages in `requirements.txt`:
* **`depthai>=3.13.0`** – Luxonis DepthAI Core API & Model Zoo
* **`Flask>=3.0.0`** – Web Studio & Companion Bridge HTTP/MJPEG server
* **`open3d>=0.19.0`** – Point cloud processing, normal estimation, and Poisson surface reconstruction
* **`opencv-python>=4.8.0`** & **`numpy>=1.24.0`** – Image processing & 3D projection
* **`pytest>=7.0.0`** – Automated test framework

---

## 2. Running the Solution

You can run the studio in **two modes**:
1. **Hosted Static Frontend + Local Companion Bridge** (recommended when hosting the UI on GitHub Pages / Cloudflare Pages / Netlify or testing with a separate static server).
2. **Standalone All-in-One Local Server** (UI + API on a single local port).

### Mode A: Hosted Web Frontend + Local Companion Bridge

#### Step 1 — Host or serve `frontend/`
The `frontend/` directory (`index.html`, `app.js`, `style.css`) has no build step and uses relative asset links:
* **Deploy publicly:** upload or connect `frontend/` to GitHub Pages, Cloudflare Pages, Netlify, Vercel, or S3.
* **Or test locally with a static file server:**
  ```bash
  python3 -m http.server 5173 --directory frontend
  ```

#### Step 2 — Run `oak_bridge.py` on the machine with the OAK-D Lite plugged in
Pass `--frontend-url` matching the **exact URL** where `frontend/` is served:

* **With a local static server on port 5173:**
  ```bash
  .venv/bin/python3 oak_bridge.py --frontend-url http://localhost:5173/ --open
  ```
* **With a hosted HTTPS site (e.g. GitHub Pages / Cloudflare Pages):**
  ```bash
  .venv/bin/python3 oak_bridge.py \
    --frontend-url https://your-user.github.io/your-repo/ \
    --open
  ```

What `oak_bridge.py` does automatically:
1. Listens on port `8765` (`127.0.0.1` on standard desktops; auto-switches to `0.0.0.0` inside ChromeOS Crostini / Docker containers so the host browser can reach it).
2. Generates a random 192-bit pairing token (override with `--token` / `OAK_BRIDGE_TOKEN`, or disable with `--no-auth`).
3. Redacts `?token=` / `&token=` values to `[REDACTED]` in Werkzeug access logs so the pairing token is never leaked into terminal scrollback, journals, or log files.
4. Enforces per-IP rate limiting (`10` failed auth attempts per `60 s` → HTTP `429`, plus a `60 req/min` cap and token-oracle guard on `/api/health`) so devices on bridged interfaces cannot hammer or brute-force the bridge.
5. Sends CORS, **Chrome Private Network Access** (`Access-Control-Allow-Private-Network: true`), and `Cross-Origin-Resource-Policy: cross-origin` headers for your frontend origin.
6. Prints and (with `--open`) launches a one-click URL:
   `https://your-user.github.io/your-repo/#bridge=http%3A%2F%2Flocalhost%3A8765&token=<token>`
   Because `#bridge` and `#token` live in the URL hash fragment, the token is never sent to the static host; `frontend/app.js` saves it to `localStorage` and scrubs the URL bar immediately.

You can also open the hosted page directly and click the **Bridge** pill in the top bar to enter the Bridge URL and pairing token manually.

> **Browser compatibility:** Chrome, Edge, and Firefox treat `http://localhost` and `http://127.0.0.1` as potentially trustworthy origins and allow `https://` hosted pages to call the local bridge. Safari blocks mixed-content HTTP requests from HTTPS pages; on Safari, run Mode B (`web_server.py`) over local HTTP.

#### Bridge CLI Options (`oak_bridge.py`)
* `--host <addr>`: Bind host (default: `127.0.0.1`, or `0.0.0.0` inside Crostini/Docker).
* `--port <port>`: Bind port (default: `8765`).
* `--frontend-url <url>`: Hosted frontend URL (auto-allowlisted for CORS and used for the `#bridge=...&token=...` launch URL).
* `--allow-origin <origin>`: Additional allowed CORS origins (repeatable or comma-separated; also supports `OAK_BRIDGE_ALLOW_ORIGINS`).
* `--token <secret>`: Custom pairing token (default: auto-generated; also supports `OAK_BRIDGE_TOKEN`).
* `--no-auth`: Disable pairing token requirement (not recommended during general browsing).
* `--model <slug|path>`: Initial Spatial AI detection model (default: `yolov6-nano`; also supports `OAK_AI_MODEL`).
* `--open`: Auto-open the paired launch URL in the default browser once `/api/health` is ready.
* `--serve-ui`: Also serve `frontend/` directly at `/` on the bridge port.

---

### Mode B: Standalone Local Web Studio (All-in-One)

Run both the UI and hardware API on a single port:
```bash
.venv/bin/python3 web_server.py --host 0.0.0.0 --port 8080
```
Then open **http://localhost:8080**. The frontend automatically detects same-origin `/api/health` and connects without needing a separate bridge URL or token.

Optional flags on `web_server.py`: `--model <slug|path>`, `--token <secret>`, `--allow-origin <origin>`, `--api-only`.

> **Security note:** Binding `web_server.py` (or `oak_bridge.py --no-auth`) to `0.0.0.0` or `::` without `--token` prints a `[SECURITY WARNING]` banner to `stderr`. Pass `--token <secret>` on untrusted networks to require authentication (with automatic `?token=[REDACTED]` access-log filtering and per-IP `429` rate limiting).

---

## 3. Switching Spatial AI Models

You can change the on-chip Myriad X (`RVC2`) detection model at any time:
* **In the Web Studio UI:** Use the **Spatial AI Model** card in the **Live Studio & 3D Measure** sidebar and click **Apply & Reload VPU**.
* **At startup via CLI or environment variable:**
  ```bash
  .venv/bin/python3 oak_bridge.py --frontend-url http://localhost:5173/ --model yolov10-nano --open
  # or
  OAK_AI_MODEL=mobilenet-ssd .venv/bin/python3 web_server.py
  ```

### Built-In Verified RVC2 Presets
| Model ID | Description | Input Size |
| --- | --- | --- |
| `yolov6-nano` | General object detection (80 COCO classes, fast default) | `512x384` |
| `yolov10-nano` | NMS-free general object detection (80 COCO classes) | `512x288` |
| `mobilenet-ssd` | Ultra-lightweight classic detector (20 Pascal VOC classes) | `300x300` |
| `ppe-detection` | Hardhats, vests, masks & safety gear (YOLOv8 Nano) | `640x640` |
| `license-plate-detection` | Vehicle license plates (YOLOv8) | `640x640` |
| `qrdet` | Fast QR code bounding box detector | `512x288` |

You can also choose **Custom HubAI slug or local `.tar.xz`...** in the UI (or pass any RVC2 detection slug / local `.rvc2.tar.xz` `NNArchive` path to `--model`). First-time Model Zoo downloads are cached automatically in `~/.cache/depthai/models`.

> **Note:** Models must be RVC2-compatible object detectors (native `YOLO` / `SSD` parser heads supported by `SpatialDetectionNetwork`). Because `StereoDepth` and `FeatureTracker` share the Myriad X VPU, lightweight **nano / tiny / MobileNet-SSD** models work best.

---

## 4. Chromebook / ChromeOS (Crostini `penguin`) Notes & Troubleshooting

Running an OAK-D Lite inside ChromeOS's Linux development environment (**Crostini**, container hostname `penguin`) introduces two platform-specific quirks that this toolkit is specifically built to handle:

### A. USB Passthrough & Re-enumeration (`03e7:2485` → `03e7:f63b`)
1. **Two USB IDs on boot:** When plugged in, the OAK-D Lite first enumerates as an unbooted bootloader (`03e7:2485`, *Intel Movidius MyriadX*). DepthAI uploads firmware over USB and the camera resets and re-enumerates as `03e7:f63b` (*Intel Movidius VSC*).
2. **Initial sharing in ChromeOS:** Make sure USB sharing is enabled in **ChromeOS Settings → Developers → Linux development environment → Manage USB devices** and approve the ChromeOS notification when **Movidius MyriadX** (and the booted device, if prompted) appears.
3. **High-Speed USB 2.0 & clean `libusb` isolation:** USB re-enumeration across the Crostini VM boundary resets the virtual USB link and can taint an existing `libusb` context. `oak_device.py` boots the camera in a clean subprocess capped to USB High-Speed (`dai.UsbSpeed.HIGH`), and `oak_worker.py` runs in an isolated `spawn` subprocess that imports `depthai` **only after** boot completes.
4. **Dropped `/dev/bus/usb` device node (`X_LINK_ERROR`):** After a reset, idle period, or abrupt process exit, ChromeOS can drop the passthrough device node under `/dev/bus/usb/001/0xx` even while `lsusb` (sysfs) still shows `03e7:2485`.
   * `oak_device.check_usb_device_status()` explicitly verifies that `/dev/bus/usb/<bus>/<dev>` exists and is read/write accessible, surfacing a clear error in the UI instead of hanging silently on `BOOTING`.
   * **Fix if this happens:** Unplug and replug the OAK-D Lite USB cable, **or** toggle **Movidius MyriadX** off and back on in **ChromeOS Settings → Developers → Linux development environment → Manage USB devices**. The running bridge will automatically detect the restored device node and resume streaming.
5. **Orphan worker prevention:** `oak_worker.py` registers Linux `PR_SET_PDEATHSIG` (`SIGTERM` on parent exit) and monitors its parent PID, and `web_server.py` handles `SIGHUP`/`SIGTERM`/`SIGINT`, preventing orphaned worker subprocesses from lingering and holding the USB handle if a terminal is closed or killed.

### B. Container Networking (`0.0.0.0`, `localhost`, and `penguin.linux.test`)
* On ChromeOS, the Chrome browser runs on the **ChromeOS host**, while `oak_bridge.py` runs inside the **`penguin` Linux container**.
* A service bound strictly to `127.0.0.1` inside `penguin` is not reachable from the ChromeOS browser (resulting in `OFFLINE • Failed to fetch`).
* **Built-in Crostini handling:**
  * `oak_bridge.py` detects Crostini via `/dev/.cros_milestone` and automatically defaults `--host` to `0.0.0.0` (while keeping pairing-token authentication, Werkzeug `?token=[REDACTED]` log filtering, and per-IP `429` rate limiting enabled) and advertises `http://localhost:8765`.
  * Binding to `0.0.0.0` or `::` without a token prints a `[SECURITY WARNING]` to `stderr`.
  * `web_server.py` automatically permits `*.linux.test` origins (such as `http://penguin.linux.test:5173`) alongside `localhost` and `127.0.0.1`.
  * `frontend/app.js` defaults to `http://localhost:8765` and automatically probes `localhost`, `*.linux.test`, and `127.0.0.1` when discovering the bridge.
* **Common pitfall:** When testing `frontend/` locally with `python3 -m http.server 5173 --directory frontend`, always pass `--frontend-url http://localhost:5173/` (plain `http://` and port `5173`, not `https://localhost/`). Also make sure only one `oak_bridge.py` instance is running on port `8765`.

---

## 5. Architecture & API Reference

### Components
* **`oak_bridge.py`** – Dedicated Companion Bridge CLI with Crostini-aware bind defaults, auto-generated pairing token, CORS/PNA setup, `--model`, and `--open` auto-pairing launch link.
* **`web_server.py`** – Flask HTTP & MJPEG server, bridge security middleware (CORS, PNA, constant-time token verification, per-IP auth & `/api/health` rate limiting, Werkzeug `?token=[REDACTED]` log redaction, and unauthenticated wildcard-bind warning), REST endpoints, and graceful signal/shutdown cleanup.
* **`oak_manager.py`** – Thread-safe supervisor (`OakLiteManager`), frame rendering for all 12 feeds, 3D projection/measurement, live point cloud & `.ply` export, background Open3D Poisson scanner, live model switching, and leak-free lazy `multiprocessing.shared_memory` lifecycle management.
* **`oak_worker.py`** – Isolated `spawn`-context worker subprocess with `PR_SET_PDEATHSIG` orphan protection that boots the OAK-D Lite before lazily importing `depthai` and runs RGB + StereoDepth + `SpatialDetectionNetwork` + `FeatureTracker` + `SystemLogger` on the Myriad X VPU.
* **`oak_device.py`** – USB High-Speed boot helper, `/dev/bus/usb` device-node verification, and hardware diagnostics.
* **`frontend/{index.html,app.js,style.css}`** – Zero-build 5-tab static web UI:
  1. **Live Studio & 3D Measure**: 12 selectable streams (`spatial_ai`, `quad`, `blend`, `depth`, `disparity`, `rgb`, `edges`, `features`, `anaglyph`, `confidence`, `left`, `right`), split view, live Spatial AI model switcher, and click-to-probe 3D $(X, Y, Z)$ mm coordinates + 2-point 3D ruler.
  2. **VPU Vision & Stereo Lab**: Simultaneous Sobel edges, optical flow feature trails, stereo coverage map, and red-cyan 3D anaglyph.
  3. **Camera ISP Controls**: Live auto/manual exposure, ISO, white balance, brightness, contrast, saturation, sharpness, and luma/chroma denoise on the Sony IMX214 sensor.
  4. **3D Scanner & Viewer**: Interactive canvas 3D point cloud viewer (live streaming or single capture), `.ply` download, background Poisson 3D mesh scanning (`.stl`/`.obj`/`.ply`), and saved scan library.
  5. **Hardware & Calibration**: Live chip temperatures, Leon CSS/MSS CPU & DDR/CMX memory telemetry, and factory intrinsics/baseline readouts.

### Key API Endpoints
| Endpoint | Method | Auth | Description |
| --- | --- | --- | --- |
| `/api/health` | `GET` | Public | Bridge discovery, version, auth status, and available colormaps |
| `/stream/<feed>?fps=15` | `GET` | Token* | MJPEG stream for any of the 12 supported feeds (`?token=` when auth enabled) |
| `/api/status` | `GET` | Token* | Lifecycle state, FPS, VPU telemetry, filtered detections, settings, active model, scan status |
| `/api/calibration` | `GET` | Token* | Hardware diagnostics, active AI model summary, and factory camera intrinsics |
| `/api/settings` | `GET/POST` | Token* | Colormap, depth min/max, blend alpha, AI confidence, edge style, feature trails |
| `/api/model` | `GET/POST` | Token* | Inspect presets & live-switch the Spatial AI VPU model (reloads worker) |
| `/api/camera_control` | `POST` | Token* | Live IMX214 ISP exposure/WB/image adjustments |
| `/api/measure` | `POST` | Token* | Calibrated 3D $(X, Y, Z)$ mm probe & optional 3D ruler distance |
| `/api/pointcloud/live` | `GET` | Token* | Live subsampled 3D RGB-D point cloud JSON |
| `/api/pointcloud/live.ply` | `GET` | Token* | Binary little-endian colored `.ply` point cloud download |
| `/api/scan/start`, `/api/scan/status`, `/api/scans` | `POST/GET` | Token* | Trigger & monitor background Poisson 3D scans and list/preview saved models |
| `/api/snapshot` | `POST` | Token* | Save a 6-channel JPEG snapshot bundle to `snapshots/` |
| `/api/reconnect` | `POST` | Token* | Restart the isolated USB hardware worker |

*\*Token required when running `oak_bridge.py` (default) or `web_server.py --token ...`; pass via `X-Bridge-Token`, `Authorization: Bearer <token>`, or `?token=<token>`.*

---

## 6. CLI 3D Scanner (to STL / OBJ / PLY)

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

## 7. Test Suites

### Offline Unit, Bridge Security & Flask API Tests (no camera required)
Verifies all **17 tests** covering shared memory lifecycle & cleanup, settings validation, all 12 rendered feeds, 3D pinhole projection & ruler math, live point cloud & binary `.ply` export, snapshot/scan library helpers, static frontend cleanliness, CORS + Chrome Private Network Access headers, pairing-token auth, Werkzeug access-log token redaction, unauthenticated wildcard-bind warning, per-IP auth & `/api/health` rate limiting, USB device-node diagnostics, orphan worker guard, AI model switcher, and Flask HTTP routes:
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

## 8. Project Structure
```
.
├── oak_bridge.py                # Local companion bridge CLI (CORS/PNA + pairing token + --model + --open)
├── web_server.py                # Flask web studio & bridge REST/MJPEG API
├── oak_manager.py               # Supervisor, frame renderer, 3D tools, model switcher & shm lifecycle
├── oak_worker.py                # Isolated spawn DepthAI VPU pipeline subprocess (with PDEATHSIG guard)
├── oak_device.py                # USB High-Speed boot helper, /dev/bus/usb checks & hardware diagnostics
├── scan_object.py               # Standalone CLI RGB-D to STL/OBJ/PLY scanner
├── run_tests.py                 # Hardware test runner
├── frontend/
│   ├── index.html               # Zero-build static Web Studio UI
│   ├── app.js                   # Bridge client, auto-pairing, model switcher, 3D viewer & UI logic
│   └── style.css                # Studio & bridge modal styles
├── tests/
│   ├── test_web_and_manager.py  # Offline unit, bridge security, USB/worker & model switcher tests
│   └── test_oak.py              # Physical OAK-D Lite hardware verification test
└── requirements.txt
```

---

## 9. License

Released under the [MIT License](LICENSE).
