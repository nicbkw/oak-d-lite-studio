import subprocess
import time
from typing import Dict, Any, Optional


def is_device_booted() -> bool:
    """Check via lsusb if the device is currently in operational mode (03e7:f63b)."""
    try:
        out = subprocess.check_output(["lsusb"]).decode()
        return "03e7:f63b" in out
    except Exception:
        return False


def is_device_attached(timeout_sec: float = 4.0) -> bool:
    """
    Check via lsusb if any Movidius / Luxonis USB device is present.
    Includes a brief retry loop to account for USB re-enumeration windows.
    """
    start = time.time()
    while time.time() - start < timeout_sec:
        try:
            out = subprocess.check_output(["lsusb"]).decode()
            if "03e7:" in out:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def boot_device(timeout_sec: int = 30) -> bool:
    """
    Boots the OAK-D Lite into operational High-Speed mode.
    Because USB re-enumeration inside containerized/virtual environments
    resets the physical link, we boot via a clean subprocess so the parent
    process's libusb context remains untainted.
    """
    if is_device_booted():
        return True

    if not is_device_attached():
        raise RuntimeError("No Luxonis / Movidius device detected on USB!")

    boot_code = """
import depthai as dai
cfg = dai.Device.Config()
b = dai.BoardConfig()
b.usb.maxSpeed = dai.UsbSpeed.HIGH
b.watchdogInitialDelayMs = 60000
cfg.board = b
devs = dai.Device.getAllAvailableDevices()
if devs:
    try:
        with dai.Device(cfg, devs[0]): pass
    except Exception: pass
"""
    subprocess.run([".venv/bin/python3", "-c", boot_code], capture_output=True)

    start = time.time()
    while time.time() - start < timeout_sec:
        time.sleep(0.5)
        if is_device_booted():
            time.sleep(1.0)  # Allow USB descriptors to settle
            return True

    return False


def get_booted_device_info(timeout_sec: int = 10):
    """
    Ensures the device is booted and returns the dai.DeviceInfo object.
    depthai is imported lazily to avoid stale libusb handle.
    """
    if not is_device_booted():
        if not boot_device():
            raise TimeoutError("Failed to boot OAK-D device into operational mode.")

    import depthai as dai

    start = time.time()
    while time.time() - start < timeout_sec:
        devs = [
            d
            for d in dai.Device.getAllConnectedDevices()
            if d.state == dai.XLinkDeviceState.X_LINK_BOOTED
        ]
        if devs:
            return devs[0]
        time.sleep(0.5)

    raise RuntimeError("Device enumerated on USB but DepthAI failed to locate it.")


def get_device_diagnostics(device=None) -> Dict[str, Any]:
    """Queries and returns hardware diagnostics from the OAK-D Lite."""
    should_close = False
    if device is None:
        dev_info = get_booted_device_info()
        import depthai as dai
        device = dai.Device(dev_info)
        should_close = True

    try:
        diagnostics = {
            "device_name": device.getDeviceName(),
            "device_id": device.getDeviceId(),
            "usb_speed": device.getUsbSpeed().name,
            "chip_temperature_c": round(device.getChipTemperature().average, 1),
            "connected_cameras": [
                {
                    "socket": cam.socket.name,
                    "sensor_name": cam.sensorName,
                    "width": cam.width,
                    "height": cam.height,
                    "has_autofocus": cam.hasAutofocus,
                }
                for cam in device.getConnectedCameraFeatures()
            ],
            "sensor_map": {
                socket.name: name
                for socket, name in device.getCameraSensorNames().items()
            },
        }
    finally:
        if should_close:
            device.close()

    return diagnostics
