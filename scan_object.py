#!/usr/bin/env python3
"""
Luxonis OAK-D Lite 3D Object Scanner & STL Generator
Captures aligned RGB-D frames, builds a 3D point cloud, estimates surface normals,
reconstructs a 3D triangle surface mesh, and exports a 3D-printable STL.
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2

import oak_device

# 1. Ensure device is booted in High-Speed mode before importing depthai
if not oak_device.boot_device():
    print("[-] Error: Could not boot OAK-D Lite.")
    sys.exit(1)

import depthai as dai
import open3d as o3d


def scan(
    num_frames=12,
    min_dist_mm=250,
    max_dist_mm=1200,
    output_dir="scan_output",
    model_name="scan_model",
):
    os.makedirs(output_dir, exist_ok=True)
    dev_info = oak_device.get_booted_device_info()
    device = dai.Device(dev_info)

    try:
        # Get factory calibrated camera intrinsics for CAM_A (RGB)
        calib = device.readCalibration()
        intrinsics_list = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, 640, 480)
        K = np.array(intrinsics_list)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        print("=" * 60)
        print("          OAK-D Lite 3D Scanner & STL Generator")
        print("=" * 60)
        print(f"  * Device:       {device.getDeviceName()} (ID: {device.getDeviceId()})")
        print(f"  * Camera Focal: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
        print(f"  * Range Window: {min_dist_mm} mm to {max_dist_mm} mm")

        # Build pipeline
        with dai.Pipeline(device) as pipeline:
            # 1. Color camera
            camRgb = pipeline.create(dai.node.Camera)
            camRgb.setSensorType(dai.CameraSensorType.COLOR)
            camRgb.build(dai.CameraBoardSocket.CAM_A, sensorFps=20)
            capRgb = dai.ImgFrameCapability()
            capRgb.size.fixed((640, 480))
            capRgb.fps.fixed(20)
            qRgb = camRgb.requestOutput(capRgb, True).createOutputQueue(maxSize=4, blocking=False)

            # 2. Stereo monochrome pair
            camLeft = pipeline.create(dai.node.Camera)
            camLeft.setSensorType(dai.CameraSensorType.MONO)
            camLeft.build(dai.CameraBoardSocket.CAM_B, sensorFps=20)

            camRight = pipeline.create(dai.node.Camera)
            camRight.setSensorType(dai.CameraSensorType.MONO)
            camRight.build(dai.CameraBoardSocket.CAM_C, sensorFps=20)

            # 3. StereoDepth aligned to RGB
            stereo = pipeline.create(dai.node.StereoDepth)
            stereo.setLeftRightCheck(True)
            stereo.setSubpixel(True)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            stereo.setOutputSize(640, 480)
            
            camLeft.requestFullResolutionOutput().link(stereo.left)
            camRight.requestFullResolutionOutput().link(stereo.right)

            qDepth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

            pipeline.start()
            print("\n[1/4] Warming up sensors and auto-exposure...")
            for _ in range(8):
                qRgb.get()
                qDepth.get()
                time.sleep(0.05)

            print(f"[2/4] Capturing {num_frames} multi-frame depth exposures for noise reduction...")
            depth_frames = []
            rgb_frames = []

            for i in range(num_frames):
                rgb_f = qRgb.get().getCvFrame()
                depth_f = qDepth.get().getFrame()  # uint16 mm
                depth_frames.append(depth_f.astype(np.float32))
                rgb_frames.append(rgb_f)
                valid_count = np.count_nonzero((depth_f >= min_dist_mm) & (depth_f <= max_dist_mm))
                print(f"  - Frame {i+1:2d}/{num_frames}: {valid_count} points in target volume")
                time.sleep(0.05)

        # Average frames to reduce sensor noise
        depth_stack = np.stack(depth_frames, axis=0)
        valid_mask = (depth_stack >= min_dist_mm) & (depth_stack <= max_dist_mm)
        valid_counts = np.sum(valid_mask, axis=0)

        with np.errstate(invalid="ignore"):
            depth_clean = np.where(valid_counts >= 3, np.sum(np.where(valid_mask, depth_stack, 0), axis=0) / np.maximum(valid_counts, 1), 0)

        best_rgb = rgb_frames[-1]
        rgb_rgb = cv2.cvtColor(best_rgb, cv2.COLOR_BGR2RGB)

        # Save 2D reference preview
        cv2.imwrite(os.path.join(output_dir, "scan_reference_photo.jpg"), best_rgb)

        # Unproject to 3D point cloud
        print("\n[3/4] Reconstructing 3D point cloud & estimating surface normals...")
        u_coords = np.arange(640)
        v_coords = np.arange(480)
        uu, vv = np.meshgrid(u_coords, v_coords)

        in_range = depth_clean > 0
        z_vals = depth_clean[in_range]
        x_vals = (uu[in_range] - cx) * z_vals / fx
        y_vals = (vv[in_range] - cy) * z_vals / fy

        # In standard 3D CAD/printing coordinate system (Z up, Y forward/up)
        # We orient: X = right, Y = up, Z = forward (towards camera)
        points = np.stack([x_vals, -y_vals, -z_vals], axis=-1)
        colors = rgb_rgb[in_range].astype(np.float64) / 255.0

        if len(points) < 100:
            print("[-] Error: Not enough depth points captured in range window.")
            print("    Tips: Bring the object to ~35-70 cm, ensure diffuse light and surface texture.")
            return False

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        # Statistical Outlier Removal
        pcd_filtered, _ = pcd.remove_statistical_outlier(nb_neighbors=25, std_ratio=1.2)
        print(f"  * Raw points:      {len(points)}")
        print(f"  * Filtered points: {len(pcd_filtered.points)}")

        # Estimate normals
        pcd_filtered.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=20.0, max_nn=30)
        )
        pcd_filtered.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

        ply_path = os.path.join(output_dir, f"{model_name}.ply")
        o3d.io.write_point_cloud(ply_path, pcd_filtered)
        print(f"  * Saved Point Cloud: {ply_path}")

        # Poisson Surface Reconstruction to create solid watertight mesh
        print("\n[4/4] Generating 3D watertight surface mesh for 3D printing...")
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_filtered, depth=7
        )

        # Prune low-density extrapolation artifacts
        densities = np.asarray(densities)
        density_threshold = np.quantile(densities, 0.15)
        mesh.remove_vertices_by_mask(densities < density_threshold)

        # Compute smooth normals
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()

        # Center mesh around origin for 3D slicer ease-of-use
        center = mesh.get_center()
        mesh.translate(-center)

        stl_path = os.path.join(output_dir, f"{model_name}.stl")
        obj_path = os.path.join(output_dir, f"{model_name}.obj")

        o3d.io.write_triangle_mesh(stl_path, mesh)
        o3d.io.write_triangle_mesh(obj_path, mesh)

        bbox = mesh.get_axis_aligned_bounding_box()
        dims = bbox.get_extent()

        print("\n" + "=" * 60)
        print("          3D SCAN & STL EXPORT COMPLETE!")
        print("=" * 60)
        print(f"  * STL File:         {stl_path}")
        print(f"  * OBJ File:         {obj_path}")
        print(f"  * Point Cloud:      {ply_path}")
        print(f"  * Mesh Vertices:    {len(mesh.vertices):,}")
        print(f"  * Triangle Faces:   {len(mesh.triangles):,}")
        print(f"  * Dimensions (mm):  {dims[0]:.1f} (W) x {dims[1]:.1f} (H) x {dims[2]:.1f} (D)")
        print("\nReady to load into Bambu Studio, PrusaSlicer, or Cura for 3D printing!")
        return True

    finally:
        device.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OAK-D Lite 3D Object Scanner")
    parser.add_argument("--frames", type=int, default=12, help="Number of frames to average (default: 12)")
    parser.add_argument("--min-dist", type=int, default=250, help="Min distance in mm (default: 250)")
    parser.add_argument("--max-dist", type=int, default=1200, help="Max distance in mm (default: 1200)")
    parser.add_argument("--outdir", type=str, default="scan_output", help="Output directory")
    parser.add_argument("--name", type=str, default="scan_model", help="Base filename for model")
    args = parser.parse_args()

    scan(
        num_frames=args.frames,
        min_dist_mm=args.min_dist,
        max_dist_mm=args.max_dist,
        output_dir=args.outdir,
        model_name=args.name,
    )
