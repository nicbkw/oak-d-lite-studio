"""
Isolated DepthAI hardware worker subprocess for Luxonis OAK-D Lite.
Always launched via multiprocessing 'spawn' context so libusb is 100% fresh
after every disconnect, USB re-enumeration, or reconnect!
"""

import time
import traceback
from collections import deque
from multiprocessing import shared_memory
from typing import Dict, Any

import numpy as np

import oak_device


FRAME_SPECS = {
    "rgb": ((480, 640, 3), np.uint8),
    "left": ((480, 640), np.uint8),
    "right": ((480, 640), np.uint8),
    "depth": ((480, 640), np.uint16),
}


def _send_event(event_q, ev_type: str, payload: Dict[str, Any]):
    try:
        event_q.put_nowait({"type": ev_type, "payload": payload})
    except Exception:
        pass


def _apply_camera_control(dai, qCtrl, params: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    if params.get("reset"):
        state.update(
            {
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
        )
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureEnable()
        ctrl.setAutoExposureCompensation(0)
        ctrl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
        ctrl.setBrightness(0)
        ctrl.setContrast(0)
        ctrl.setSaturation(0)
        ctrl.setSharpness(1)
        ctrl.setLumaDenoise(1)
        ctrl.setChromaDenoise(1)
        qCtrl.send(ctrl)
        return dict(state)

    ctrl = dai.CameraControl()

    if "auto_exposure" in params:
        state["auto_exposure"] = bool(params["auto_exposure"])
    if "exposure_us" in params:
        state["exposure_us"] = max(100, min(33000, int(params["exposure_us"])))
    if "iso" in params:
        state["iso"] = max(100, min(1600, int(params["iso"])))

    if state["auto_exposure"]:
        ctrl.setAutoExposureEnable()
        if "exp_comp" in params:
            val = max(-9, min(9, int(params["exp_comp"])))
            state["exp_comp"] = val
            ctrl.setAutoExposureCompensation(val)
    else:
        ctrl.setManualExposure(int(state["exposure_us"]), int(state["iso"]))

    if "auto_wb" in params:
        state["auto_wb"] = bool(params["auto_wb"])
    if "wb_temp" in params:
        state["wb_temp"] = max(1000, min(12000, int(params["wb_temp"])))

    if state["auto_wb"]:
        ctrl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
    else:
        ctrl.setManualWhiteBalance(int(state["wb_temp"]))

    for key, setter, lo, hi in [
        ("brightness", ctrl.setBrightness, -10, 10),
        ("contrast", ctrl.setContrast, -10, 10),
        ("saturation", ctrl.setSaturation, -10, 10),
        ("sharpness", ctrl.setSharpness, 0, 4),
        ("luma_denoise", ctrl.setLumaDenoise, 0, 4),
        ("chroma_denoise", ctrl.setChromaDenoise, 0, 4),
    ]:
        if key in params:
            val = max(lo, min(hi, int(params[key])))
            state[key] = val
            setter(val)

    qCtrl.send(ctrl)
    return dict(state)


def worker_main(shm_names: Dict[str, str], shm_lock, cmd_q, event_q, stop_ev, initial_isp: Dict[str, Any]):
    """
    Entry point for the spawned OAK-D Lite worker process.
    Crucial: depthai is ONLY imported AFTER oak_device.boot_device() completes,
    ensuring a completely clean libusb context across USB re-enumeration.
    """
    shms = {}
    shm_arrays = {}

    try:
        # Attach to parent-allocated shared memory buffers
        for key, (shape, dtype) in FRAME_SPECS.items():
            s = shared_memory.SharedMemory(name=shm_names[key])
            shms[key] = s
            shm_arrays[key] = np.ndarray(shape, dtype=dtype, buffer=s.buf)

        _send_event(
            event_q,
            "state",
            {"state": "booting", "message": "Booting OAK-D Lite into USB High-Speed mode..."},
        )

        if not oak_device.is_device_attached(timeout_sec=3.0):
            _send_event(
                event_q,
                "state",
                {"state": "waiting_for_device", "message": "OAK-D Lite not detected on USB. Plug in to auto-start."},
            )
            return

        if not oak_device.boot_device(timeout_sec=35):
            raise RuntimeError("Could not boot OAK-D Lite over USB.")

        if stop_ev.is_set():
            return

        # Lazy import depthai AFTER boot so libusb context is 100% clean
        import depthai as dai

        dev_info = oak_device.get_booted_device_info(timeout_sec=12)

        _send_event(
            event_q,
            "state",
            {"state": "booting", "message": f"DepthAI {dai.__version__}: loading YOLOv6-Nano & starting VPU pipeline..."},
        )

        model_desc = dai.NNModelDescription("yolov6-nano", platform="RVC2")
        model_path = dai.getModelFromZoo(model_desc)
        nn_archive = dai.NNArchive(str(model_path))

        isp_state = dict(initial_isp)

        with dai.Device(dev_info) as device:
            diag = oak_device.get_device_diagnostics(device)
            diag["depthai_version"] = dai.__version__

            calib = device.readCalibration()
            K_rgb = np.array(
                calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, 640, 480),
                dtype=np.float64,
            )
            K_left = np.array(
                calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B, 640, 480),
                dtype=np.float64,
            )
            K_right = np.array(
                calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_C, 640, 480),
                dtype=np.float64,
            )
            calib_info = {
                "baseline_cm": round(float(calib.getBaselineDistance()), 3),
                "fov_rgb_deg": round(float(calib.getFov(dai.CameraBoardSocket.CAM_A)), 2),
                "fov_left_deg": round(float(calib.getFov(dai.CameraBoardSocket.CAM_B)), 2),
                "fov_right_deg": round(float(calib.getFov(dai.CameraBoardSocket.CAM_C)), 2),
                "rgb_intrinsics_640x480": {
                    "fx": round(float(K_rgb[0, 0]), 2),
                    "fy": round(float(K_rgb[1, 1]), 2),
                    "cx": round(float(K_rgb[0, 2]), 2),
                    "cy": round(float(K_rgb[1, 2]), 2),
                    "matrix": [[round(float(v), 2) for v in row] for row in K_rgb],
                },
                "left_intrinsics_640x480": {
                    "fx": round(float(K_left[0, 0]), 2),
                    "fy": round(float(K_left[1, 1]), 2),
                    "cx": round(float(K_left[0, 2]), 2),
                    "cy": round(float(K_left[1, 2]), 2),
                },
                "right_intrinsics_640x480": {
                    "fx": round(float(K_right[0, 0]), 2),
                    "fy": round(float(K_right[1, 1]), 2),
                    "cx": round(float(K_right[0, 2]), 2),
                    "cy": round(float(K_right[1, 2]), 2),
                },
            }

            # Build balanced USB 2.0 / CMX-safe pipeline (10 FPS -> ~21 MB/s over USB 2.0)
            with dai.Pipeline(device) as pipeline:
                fps_target = 10

                camRgb = pipeline.create(dai.node.Camera).build(
                    dai.CameraBoardSocket.CAM_A, sensorFps=fps_target
                )
                camLeft = pipeline.create(dai.node.Camera).build(
                    dai.CameraBoardSocket.CAM_B, sensorFps=fps_target
                )
                camRight = pipeline.create(dai.node.Camera).build(
                    dai.CameraBoardSocket.CAM_C, sensorFps=fps_target
                )

                capRgb = dai.ImgFrameCapability()
                capRgb.size.fixed((640, 480))
                capRgb.fps.fixed(fps_target)
                rgbOut = camRgb.requestOutput(capRgb, True)

                # On-chip StereoDepth aligned to RGB
                stereo = pipeline.create(dai.node.StereoDepth)
                stereo.setLeftRightCheck(True)
                stereo.setSubpixel(True)
                stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
                stereo.setOutputSize(640, 480)
                camLeft.requestFullResolutionOutput().link(stereo.left)
                camRight.requestFullResolutionOutput().link(stereo.right)

                # On-chip Spatial AI Detection (YOLOv6-Nano 80 COCO classes)
                spatial = pipeline.create(dai.node.SpatialDetectionNetwork).build(
                    camRgb, stereo, nn_archive, fps=fps_target
                )
                spatial.setConfidenceThreshold(0.25)
                spatial.setBoundingBoxScaleFactor(0.5)
                spatial.setDepthLowerThreshold(100)
                spatial.setDepthUpperThreshold(10000)

                # On-chip Optical Flow Feature Tracker (lightweight 1 SHAVE / 1 CMX slice)
                ft = pipeline.create(dai.node.FeatureTracker)
                ft.setHardwareResources(1, 1)
                try:
                    cfg = ft.initialConfig.get()
                    cfg.featureMaintainer.numTargetFeatures = 160
                    ft.initialConfig.set(cfg)
                except Exception:
                    pass
                stereo.syncedLeft.link(ft.inputImage)

                # Real-time VPU SystemLogger
                sysLog = pipeline.create(dai.node.SystemLogger)
                sysLog.setRate(1.0)

                # Output queues (tiny maxSize=1 so we always pull freshest frames with zero lag)
                qRgb = rgbOut.createOutputQueue(maxSize=1, blocking=False)
                qLeft = stereo.syncedLeft.createOutputQueue(maxSize=1, blocking=False)
                qRight = stereo.syncedRight.createOutputQueue(maxSize=1, blocking=False)
                qDepth = stereo.depth.createOutputQueue(maxSize=1, blocking=False)
                qDet = spatial.out.createOutputQueue(maxSize=1, blocking=False)
                qFt = ft.outputFeatures.createOutputQueue(maxSize=1, blocking=False)
                qSys = sysLog.out.createOutputQueue(maxSize=1, blocking=False)
                qCtrl = camRgb.inputControl.createInputQueue()

                pipeline.start()
                class_names = list(spatial.getClasses())

                _send_event(
                    event_q,
                    "ready",
                    {
                        "diagnostics": diag,
                        "calibration": calib_info,
                        "intrinsics": K_rgb.tolist(),
                        "class_names": class_names,
                        "depthai_version": dai.__version__,
                    },
                )

                fps_times = {k: deque(maxlen=20) for k in ("rgb", "depth", "det", "ft")}
                seq = {"rgb": 0, "left": 0, "right": 0, "depth": 0}
                last_meta_push = 0.0
                last_frame_seen = time.time()

                while not stop_ev.is_set() and pipeline.isRunning():
                    # Handle inbound commands (Camera ISP controls)
                    while not cmd_q.empty():
                        try:
                            cmd = cmd_q.get_nowait()
                        except Exception:
                            break
                        if cmd.get("type") == "camera_control":
                            try:
                                new_state = _apply_camera_control(dai, qCtrl, cmd.get("params", {}), isp_state)
                                _send_event(event_q, "isp_state", {"camera_control": new_state})
                            except Exception as exc:
                                _send_event(event_q, "isp_error", {"error": str(exc)})

                    now = time.time()
                    got_any = False
                    got_frame = False

                    if qRgb.has():
                        frame = qRgb.get().getCvFrame()
                        if frame.shape == (480, 640, 3):
                            with shm_lock:
                                np.copyto(shm_arrays["rgb"], frame)
                            seq["rgb"] += 1
                            fps_times["rgb"].append(now)
                            got_frame = True
                        got_any = True

                    if qLeft.has():
                        frame = qLeft.get().getCvFrame()
                        if frame.shape == (480, 640):
                            with shm_lock:
                                np.copyto(shm_arrays["left"], frame)
                            seq["left"] += 1
                            got_frame = True
                        got_any = True

                    if qRight.has():
                        frame = qRight.get().getCvFrame()
                        if frame.shape == (480, 640):
                            with shm_lock:
                                np.copyto(shm_arrays["right"], frame)
                            seq["right"] += 1
                            got_frame = True
                        got_any = True

                    if qDepth.has():
                        frame = qDepth.get().getFrame()
                        if frame.shape == (480, 640):
                            with shm_lock:
                                np.copyto(shm_arrays["depth"], frame)
                            seq["depth"] += 1
                            fps_times["depth"].append(now)
                            got_frame = True
                        got_any = True

                    if qDet.has():
                        det_msg = qDet.get()
                        parsed = []
                        for d in det_msg.detections:
                            lid = int(d.label)
                            lname = class_names[lid] if 0 <= lid < len(class_names) else f"class_{lid}"
                            coords = d.spatialCoordinates
                            parsed.append(
                                {
                                    "label_id": lid,
                                    "label": lname,
                                    "confidence": round(float(d.confidence), 3),
                                    "xmin": max(0.0, min(1.0, float(d.xmin))),
                                    "ymin": max(0.0, min(1.0, float(d.ymin))),
                                    "xmax": max(0.0, min(1.0, float(d.xmax))),
                                    "ymax": max(0.0, min(1.0, float(d.ymax))),
                                    "x_mm": round(float(coords.x), 1),
                                    "y_mm": round(float(coords.y), 1),
                                    "z_mm": round(float(coords.z), 1),
                                }
                            )
                        fps_times["det"].append(now)
                        _send_event(event_q, "detections", {"detections": parsed})
                        got_any = True

                    if qFt.has():
                        ft_msg = qFt.get()
                        pts = [(int(f.id), float(f.position.x), float(f.position.y)) for f in ft_msg.trackedFeatures]
                        fps_times["ft"].append(now)
                        _send_event(event_q, "features", {"features": pts})
                        got_any = True

                    if qSys.has():
                        s = qSys.get()
                        tel = {
                            "temp_avg": round(float(s.chipTemperature.average), 1),
                            "temp_css": round(float(s.chipTemperature.css), 1),
                            "temp_mss": round(float(s.chipTemperature.mss), 1),
                            "temp_upa": round(float(s.chipTemperature.upa), 1),
                            "temp_dss": round(float(s.chipTemperature.dss), 1),
                            "cpu_css": round(float(s.leonCssCpuUsage.average) * 100.0, 1),
                            "cpu_mss": round(float(s.leonMssCpuUsage.average) * 100.0, 1),
                            "ddr_used_mb": round(float(s.ddrMemoryUsage.used) / (1024 * 1024), 1),
                            "ddr_total_mb": round(float(s.ddrMemoryUsage.total) / (1024 * 1024), 1),
                            "cmx_used_mb": round(float(s.cmxMemoryUsage.used) / (1024 * 1024), 2),
                            "cmx_total_mb": round(float(s.cmxMemoryUsage.total) / (1024 * 1024), 2),
                            "css_mem_used_mb": round(float(s.leonCssMemoryUsage.used) / (1024 * 1024), 1),
                            "css_mem_total_mb": round(float(s.leonCssMemoryUsage.total) / (1024 * 1024), 1),
                            "mss_mem_used_mb": round(float(s.leonMssMemoryUsage.used) / (1024 * 1024), 1),
                            "mss_mem_total_mb": round(float(s.leonMssMemoryUsage.total) / (1024 * 1024), 1),
                            "updated_at": now,
                        }
                        _send_event(event_q, "telemetry", {"telemetry": tel})
                        got_any = True

                    if got_frame:
                        last_frame_seen = now

                    # Push sequence + FPS heartbeat periodically
                    if now - last_meta_push >= 0.12:
                        fps_out = {}
                        for k, dq in fps_times.items():
                            if len(dq) >= 2 and dq[-1] > dq[0]:
                                fps_out[k] = round((len(dq) - 1) / (dq[-1] - dq[0]), 1)
                            else:
                                fps_out[k] = 0.0
                        _send_event(
                            event_q,
                            "heartbeat",
                            {"seq": dict(seq), "fps": fps_out, "last_frame_age": round(now - last_frame_seen, 2)},
                        )
                        last_meta_push = now

                    # Internal worker stall detector (if USB silently hung for >7s)
                    if now - last_frame_seen > 7.5:
                        raise RuntimeError("USB stream stalled (no frames received for 7.5s)")

                    if not got_any:
                        time.sleep(0.008)

    except Exception as exc:
        _send_event(
            event_q,
            "error",
            {"error": str(exc), "trace": traceback.format_exc()[-400:]},
        )
    finally:
        shm_arrays.clear()
        for s in shms.values():
            try:
                s.close()
            except Exception:
                pass
