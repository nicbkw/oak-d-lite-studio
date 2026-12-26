import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

_LSUSB_MOVIDIUS_RE = re.compile(
    r"^Bus\s+(\d+)\s+Device\s+(\d+):\s+ID\s+(03e7:[0-9a-fA-F]{4})(.*)$",
    re.IGNORECASE,
)


def _is_crostini_env() -> bool:
    return os.path.exists("/dev/.cros_milestone")


def find_movidius_usb_devices(
    lsusb_output: Optional[str] = None,
    dev_usb_root: str = "/dev/bus/usb",
) -> List[Dict[str, Any]]:
    """
    Parse `lsusb` output for Intel Movidius / Luxonis (03e7:xxxx) devices and
    inspect whether each device's `/dev/bus/usb/<bus>/<dev>` node exists and is
    read/write accessible.
    """
    if lsusb_output is None:
        try:
            lsusb_output = subprocess.check_output(["lsusb"], timeout=4).decode(
                errors="replace"
            )
        except Exception:
            return []

    has_usb_devfs = os.path.isdir(dev_usb_root)
    devices: List[Dict[str, Any]] = []

    for line in lsusb_output.splitlines():
        m = _LSUSB_MOVIDIUS_RE.match(line.strip())
        if not m:
            continue
        bus, dev, usb_id, desc = m.groups()
        usb_id_lower = usb_id.lower()
        dev_path = os.path.join(dev_usb_root, bus.zfill(3), dev.zfill(3))
        if has_usb_devfs:
            node_exists = os.path.exists(dev_path)
            node_accessible = node_exists and os.access(dev_path, os.R_OK | os.W_OK)
        else:
            node_exists = True
            node_accessible = True

        devices.append(
            {
                "bus": bus.zfill(3),
                "device": dev.zfill(3),
                "usb_id": usb_id_lower,
                "booted": usb_id_lower == "03e7:f63b",
                "description": desc.strip(),
                "dev_path": dev_path,
                "node_exists": node_exists,
                "node_accessible": node_accessible,
            }
        )

    return devices


def check_usb_device_status(
    lsusb_output: Optional[str] = None,
    dev_usb_root: str = "/dev/bus/usb",
) -> Dict[str, Any]:
    """
    Return structured USB readiness for OAK-D Lite:
      - status == "ready"             (device present, /dev/bus/usb node accessible)
      - status == "not_found"         (no 03e7:xxxx device in lsusb)
      - status == "missing_node"      (in lsusb/sysfs, but /dev/bus/usb/<bus>/<dev> is missing)
      - status == "permission_denied" (node exists, but current user lacks R/W access)
    """
    devices = find_movidius_usb_devices(
        lsusb_output=lsusb_output, dev_usb_root=dev_usb_root
    )
    if not devices:
        return {
            "status": "not_found",
            "attached": False,
            "booted": False,
            "devices": [],
            "message": "OAK-D Lite not detected on USB. Plug in to auto-start.",
        }

    # Prefer an already-booted device if multiple entries ever appear briefly
    primary = next((d for d in devices if d["booted"]), devices[0])

    if not primary["node_exists"]:
        hint = (
            "replug the USB cable or toggle Movidius MyriadX in ChromeOS Settings -> "
            "Developers -> Linux -> Manage USB devices"
            if _is_crostini_env()
            else "replug the USB cable or re-attach USB passthrough"
        )
        return {
            "status": "missing_node",
            "attached": True,
            "booted": primary["booted"],
            "devices": devices,
            "message": (
                f"OAK-D Lite seen in lsusb ({primary['usb_id']} at {primary['dev_path']}), "
                f"but USB device node is missing — {hint}."
            ),
        }

    if not primary["node_accessible"]:
        return {
            "status": "permission_denied",
            "attached": True,
            "booted": primary["booted"],
            "devices": devices,
            "message": (
                f"OAK-D Lite found at {primary['dev_path']} ({primary['usb_id']}), "
                "but read/write permission was denied — check udev rules or USB permissions."
            ),
        }

    return {
        "status": "ready",
        "attached": True,
        "booted": primary["booted"],
        "devices": devices,
        "message": "OAK-D Lite USB device ready.",
    }


def is_device_booted() -> bool:
    """Check if the device is in operational mode (03e7:f63b) with an accessible USB node."""
    st = check_usb_device_status()
    return st["status"] == "ready" and st["booted"]


def is_device_attached(timeout_sec: float = 4.0) -> bool:
    """
    Check via lsusb if any Movidius / Luxonis USB device is present.
    Includes a brief retry loop to account for USB re-enumeration windows.
    """
    start = time.time()
    while True:
        if find_movidius_usb_devices():
            return True
        if time.time() - start >= timeout_sec:
            return False
        time.sleep(0.3)


def boot_device(timeout_sec: int = 30) -> bool:
    """
    Boots the OAK-D Lite into operational High-Speed mode.
    Because USB re-enumeration inside containerized/virtual environments
    resets the physical link, we boot via a clean subprocess so the parent
    process's libusb context remains untainted.
    """
    usb_state = check_usb_device_status()
    if usb_state["status"] == "ready" and usb_state["booted"]:
        return True

    if usb_state["status"] == "not_found":
        if not is_device_attached():
            raise RuntimeError("No Luxonis / Movidius device detected on USB!")
        usb_state = check_usb_device_status()

    if usb_state["status"] in ("missing_node", "permission_denied"):
        raise RuntimeError(usb_state["message"])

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
    py_exe = sys.executable or ".venv/bin/python3"
    subprocess.run([py_exe, "-c", boot_code], capture_output=True)

    start = time.time()
    missing_node_since: Optional[float] = None
    while time.time() - start < timeout_sec:
        time.sleep(0.5)
        st = check_usb_device_status()
        if st["status"] == "ready" and st["booted"]:
            time.sleep(1.0)  # Allow USB descriptors to settle
            return True
        if st["status"] == "missing_node":
            if missing_node_since is None:
                missing_node_since = time.time()
            elif time.time() - missing_node_since >= 6.0:
                raise RuntimeError(st["message"])
        else:
            missing_node_since = None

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
