import os
import time
import pytest
import cv2
import numpy as np

import oak_device


def test_oak_hardware_and_spatial_pipeline():
    """
    Comprehensive hardware and spatial AI pipeline verification:
      1. Hardware enumeration & diagnostics (OAK-D Lite, IMX214, OV7251 x2, thermals)
      2. 13MP Color Camera streaming (Sony IMX214 on CAM_A)
      3. Left Monochrome Camera streaming (OmniVision OV7251 on CAM_B)
      4. Right Monochrome Camera streaming (OmniVision OV7251 on CAM_C)
      5. On-chip StereoDepth disparity computation
      6. Verification and export of live sample frames to test_output/
    """
    print("\n" + "=" * 60)
    print("         OAK-D Lite Hardware & Pipeline Test")
    print("=" * 60)

    # Step 1: Boot device into operational mode
    assert oak_device.boot_device(), "Failed to boot OAK-D Lite into operational mode"

    import depthai as dai

    dev_info = oak_device.get_booted_device_info()
    device = dai.Device(dev_info)

    try:
        # Step 2: Diagnostics verification
        diag = oak_device.get_device_diagnostics(device)
        print(f"\n[+] Hardware Diagnostics:")
        print(f"  * Product Name:      {diag['device_name']}")
        print(f"  * Device ID (MxID):  {diag['device_id']}")
        print(f"  * USB Speed:         {diag['usb_speed']}")
        print(f"  * Chip Temperature:  {diag['chip_temperature_c']} °C")
        print("  * Sensors Detected:")
        for cam in diag["connected_cameras"]:
            af = "Auto-Focus" if cam["has_autofocus"] else "Fixed-Focus"
            print(f"     - Socket {cam['socket']:5}: {cam['sensor_name']} ({cam['width']}x{cam['height']}, {af})")

        assert diag["device_name"] == "OAK-D-LITE"
        assert "IMX214" in diag["sensor_map"].values(), "RGB sensor IMX214 not detected"
        assert list(diag["sensor_map"].values()).count("OV7251") == 2, "Stereo OV7251 sensors not detected"
        assert 15.0 <= diag["chip_temperature_c"] <= 85.0, f"Abnormal temperature: {diag['chip_temperature_c']}°C"

        # Step 3: Multi-camera + StereoDepth pipeline
        print("\n[+] Initializing multi-stream Spatial AI pipeline...")
        with dai.Pipeline(device) as pipeline:
            # Color
            camRgb = pipeline.create(dai.node.Camera)
            camRgb.setSensorType(dai.CameraSensorType.COLOR)
            camRgb.build(dai.CameraBoardSocket.CAM_A, sensorFps=20)
            capRgb = dai.ImgFrameCapability()
            capRgb.size.fixed((640, 480))
            capRgb.fps.fixed(20)
            qRgb = camRgb.requestOutput(capRgb, True).createOutputQueue(maxSize=4, blocking=False)

            # Left Mono
            camLeft = pipeline.create(dai.node.Camera)
            camLeft.setSensorType(dai.CameraSensorType.MONO)
            camLeft.build(dai.CameraBoardSocket.CAM_B, sensorFps=20)
            capLeft = dai.ImgFrameCapability()
            capLeft.size.fixed((640, 480))
            capLeft.fps.fixed(20)
            qLeft = camLeft.requestOutput(capLeft, True).createOutputQueue(maxSize=4, blocking=False)

            # Right Mono
            camRight = pipeline.create(dai.node.Camera)
            camRight.setSensorType(dai.CameraSensorType.MONO)
            camRight.build(dai.CameraBoardSocket.CAM_C, sensorFps=20)
            capRight = dai.ImgFrameCapability()
            capRight.size.fixed((640, 480))
            capRight.fps.fixed(20)
            qRight = camRight.requestOutput(capRight, True).createOutputQueue(maxSize=4, blocking=False)

            # StereoDepth hardware calculation
            stereo = pipeline.create(dai.node.StereoDepth)
            stereo.setLeftRightCheck(True)
            stereo.setSubpixel(True)
            camLeft.requestFullResolutionOutput().link(stereo.left)
            camRight.requestFullResolutionOutput().link(stereo.right)
            qDisp = stereo.disparity.createOutputQueue(maxSize=4, blocking=False)

            pipeline.start()
            print("[+] Pipeline running! Streaming frames from all 4 outputs...")

            # Warmup AE
            for _ in range(6):
                qRgb.get()
                qLeft.get()
                qRight.get()
                qDisp.get()
                time.sleep(0.05)

            # Test frame captures from all 4 streams
            last_rgb = None
            last_left = None
            last_right = None
            last_disp = None

            for i in range(5):
                last_rgb = qRgb.get().getCvFrame()
                last_left = qLeft.get().getCvFrame()
                last_right = qRight.get().getCvFrame()
                last_disp = qDisp.get().getFrame()

                # Verify frame shapes
                assert last_rgb.shape == (480, 640, 3), f"Invalid RGB shape: {last_rgb.shape}"
                assert last_left.shape == (480, 640), f"Invalid Left shape: {last_left.shape}"
                assert last_right.shape == (480, 640), f"Invalid Right shape: {last_right.shape}"
                assert last_disp.shape == (480, 640), f"Invalid Disparity shape: {last_disp.shape}"

                # Verify valid image data
                assert last_rgb.mean() > 0, "RGB frame is empty"
                assert last_left.mean() > 0, "Left mono frame is empty"
                assert last_right.mean() > 0, "Right mono frame is empty"
                assert last_disp.max() > 0, "Disparity map has no stereo matches"

                print(f"  - Frame {i+1}: RGB mean={last_rgb.mean():.1f}, Left mean={last_left.mean():.1f}, Disp max={last_disp.max()}")
                time.sleep(0.05)

            # Export artifacts
            os.makedirs("test_output", exist_ok=True)
            cv2.imwrite("test_output/rgb.jpg", last_rgb)
            cv2.imwrite("test_output/left.jpg", last_left)
            cv2.imwrite("test_output/right.jpg", last_right)

            disp_vis = (last_disp * (255.0 / stereo.initialConfig.getMaxDisparity())).astype(np.uint8)
            disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
            cv2.imwrite("test_output/disparity.jpg", disp_color)

            print("\n[+] Exported test artifacts to 'test_output/':")
            print("  * test_output/rgb.jpg       (13MP RGB Sony IMX214 stream)")
            print("  * test_output/left.jpg      (Left mono OmniVision OV7251)")
            print("  * test_output/right.jpg     (Right mono OmniVision OV7251)")
            print("  * test_output/disparity.jpg (Hardware Stereo Disparity colormap)")

    finally:
        device.close()
        print("\n[+] Device connection closed cleanly.")
