#!/usr/bin/env python3
"""
3D Point Cloud Inference and Visualization Script

This script performs inference using the ARCroco3DStereo model and visualizes the
resulting 3D point clouds with the PointCloudViewer. Use the command-line arguments
to adjust parameters such as the model checkpoint path, image sequence directory,
image size, device, etc.

Usage:
    python demo.py [--model_path MODEL_PATH] [--seq_path SEQ_PATH] [--size IMG_SIZE]
                            [--device DEVICE] [--vis_threshold VIS_THRESHOLD] [--output_dir OUT_DIR] [--export_glb]

Example:
    python demo.py --model_path src/cut3r_512_dpt_4_64.pth \
        --seq_path examples/001 --device cuda --size 512 --export_glb
"""

import os
import numpy as np
import torch
import time
import glob
import random
import cv2
import argparse
import tempfile
import shutil
from copy import deepcopy
from add_ckpt_path import add_path_to_dust3r
import imageio.v2 as iio
import trimesh

# Set random seed for reproducibility.
random.seed(42)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run 3D point cloud inference and visualization using ARCroco3DStereo."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="src/cut3r_512_dpt_4_64.pth",
        help="Path to the pretrained model checkpoint.",
    )
    parser.add_argument(
        "--seq_path",
        type=str,
        default="/data/zhanpeng/pySpatial/CUT3R/examples/moreDemo",
        help="Path to the directory containing the image sequence.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (e.g., 'cuda' or 'cpu').",
    )
    parser.add_argument(
        "--size",
        type=int,
        default="512",
        help="Shape that input images will be rescaled to; if using 224+linear model, choose 224 otherwise 512",
    )
    parser.add_argument(
        "--vis_threshold",
        type=float,
        default=1,
        help="Visualization threshold for the point cloud viewer. Ranging from 1 to INF",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./result/more_outroom",
        help="value for tempfile.tempdir",
    )
    parser.add_argument(
        "--export_glb",
        action="store_true",
        default=True,
        help="Export point cloud as GLB file for MeshLab visualization",
    )

    return parser.parse_args()


def prepare_input(
    img_paths, img_mask, size, raymaps=None, raymap_mask=None, revisit=1, update=True
):
    """
    Prepare input views for inference from a list of image paths.

    Args:
        img_paths (list): List of image file paths.
        img_mask (list of bool): Flags indicating valid images.
        size (int): Target image size.
        raymaps (list, optional): List of ray maps.
        raymap_mask (list, optional): Flags indicating valid ray maps.
        revisit (int): How many times to revisit each view.
        update (bool): Whether to update the state on revisits.

    Returns:
        list: A list of view dictionaries.
    """
    # Import image loader (delayed import needed after adding ckpt path).
    from src.dust3r.utils.image import load_images

    images = load_images(img_paths, size=size)
    views = []

    if raymaps is None and raymap_mask is None:
        # Only images are provided.
        for i in range(len(images)):
            view = {
                "img": images[i]["img"],
                "ray_map": torch.full(
                    (
                        images[i]["img"].shape[0],
                        6,
                        images[i]["img"].shape[-2],
                        images[i]["img"].shape[-1],
                    ),
                    torch.nan,
                ),
                "true_shape": torch.from_numpy(images[i]["true_shape"]),
                "idx": i,
                "instance": str(i),
                "camera_pose": torch.from_numpy(np.eye(4, dtype=np.float32)).unsqueeze(
                    0
                ),
                "img_mask": torch.tensor(True).unsqueeze(0),
                "ray_mask": torch.tensor(False).unsqueeze(0),
                "update": torch.tensor(True).unsqueeze(0),
                "reset": torch.tensor(False).unsqueeze(0),
            }
            views.append(view)
    else:
        # Combine images and raymaps.
        num_views = len(images) + len(raymaps)
        assert len(img_mask) == len(raymap_mask) == num_views
        assert sum(img_mask) == len(images) and sum(raymap_mask) == len(raymaps)

        j = 0
        k = 0
        for i in range(num_views):
            view = {
                "img": (
                    images[j]["img"]
                    if img_mask[i]
                    else torch.full_like(images[0]["img"], torch.nan)
                ),
                "ray_map": (
                    raymaps[k]
                    if raymap_mask[i]
                    else torch.full_like(raymaps[0], torch.nan)
                ),
                "true_shape": (
                    torch.from_numpy(images[j]["true_shape"])
                    if img_mask[i]
                    else torch.from_numpy(np.int32([raymaps[k].shape[1:-1][::-1]]))
                ),
                "idx": i,
                "instance": str(i),
                "camera_pose": torch.from_numpy(np.eye(4, dtype=np.float32)).unsqueeze(
                    0
                ),
                "img_mask": torch.tensor(img_mask[i]).unsqueeze(0),
                "ray_mask": torch.tensor(raymap_mask[i]).unsqueeze(0),
                "update": torch.tensor(img_mask[i]).unsqueeze(0),
                "reset": torch.tensor(False).unsqueeze(0),
            }
            if img_mask[i]:
                j += 1
            if raymap_mask[i]:
                k += 1
            views.append(view)
        assert j == len(images) and k == len(raymaps)

    if revisit > 1:
        new_views = []
        for r in range(revisit):
            for i, view in enumerate(views):
                new_view = deepcopy(view)
                new_view["idx"] = r * len(views) + i
                new_view["instance"] = str(r * len(views) + i)
                if r > 0 and not update:
                    new_view["update"] = torch.tensor(False).unsqueeze(0)
                new_views.append(new_view)
        return new_views

    return views


def export_point_cloud_to_glb(pts3ds_other, colors, conf, cam_dict, outdir, vis_threshold=1.0):
    """
    Export point clouds and cameras to GLB format for visualization in MeshLab.

    Args:
        pts3ds_other: List of point clouds (each as torch tensor)
        colors: List of color arrays for each point cloud
        conf: List of confidence maps
        cam_dict: Camera parameters dictionary with poses and intrinsics
        outdir: Output directory
        vis_threshold: Minimum confidence threshold for points to include
    """
    print("Exporting point cloud to GLB format...")

    # Combine all point clouds and colors
    all_points = []
    all_colors = []

    for i, (pts, color, confidence) in enumerate(zip(pts3ds_other, colors, conf)):
        # Convert to numpy if needed
        if isinstance(pts, torch.Tensor):
            pts = pts.cpu().numpy()
        if isinstance(color, torch.Tensor):
            color = color.cpu().numpy()
        if isinstance(confidence, torch.Tensor):
            confidence = confidence.cpu().numpy()

        # Reshape to point cloud format (N, 3)
        H, W = pts.shape[:2]
        points = pts.reshape(-1, 3)
        colors_reshaped = color.reshape(-1, 3)
        conf_reshaped = confidence.reshape(-1)

        # Filter by confidence threshold
        valid_mask = conf_reshaped >= vis_threshold
        valid_points = points[valid_mask]
        valid_colors = colors_reshaped[valid_mask]

        # Remove invalid points (NaN or inf)
        finite_mask = np.isfinite(valid_points).all(axis=1)
        valid_points = valid_points[finite_mask]
        valid_colors = valid_colors[finite_mask]

        if len(valid_points) > 0:
            all_points.append(valid_points)
            # Ensure colors are in [0, 1] range
            valid_colors = np.clip(valid_colors, 0, 1)
            all_colors.append(valid_colors)

    if not all_points:
        print("No valid points found for export.")
        return

    # Combine all points and colors
    combined_points = np.vstack(all_points)
    combined_colors = np.vstack(all_colors)

    # Convert colors to 0-255 range for trimesh
    combined_colors = (combined_colors * 255).astype(np.uint8)

    # Create camera frustum meshes
    def create_camera_frustum(R, t, focal, pp, scale=0.1):
        """Create a camera frustum mesh."""
        # Camera center in world coordinates (R, t are c2w)
        cam_center = t

        # Define frustum corners in camera coordinates
        # Use a small depth for visualization
        depth = scale * 2
        img_size = 512  # Approximate image size for frustum

        # Normalized image coordinates for frustum corners
        corners_2d = np.array([
            [-img_size/2, -img_size/2],
            [img_size/2, -img_size/2],
            [img_size/2, img_size/2],
            [-img_size/2, img_size/2]
        ])

        # Convert to camera coordinates
        corners_cam = np.zeros((5, 3))
        corners_cam[0] = [0, 0, 0]  # Camera center

        for i, (x, y) in enumerate(corners_2d):
            # Unproject to camera coordinates
            x_cam = (x - pp[0]) * depth / focal
            y_cam = (y - pp[1]) * depth / focal
            corners_cam[i+1] = [x_cam, y_cam, depth]

        # Transform to world coordinates (R, t are c2w)
        corners_world = np.zeros_like(corners_cam)
        for i, corner in enumerate(corners_cam):
            corners_world[i] = R @ corner + cam_center

        # Define frustum edges
        edges = [
            [0, 1], [0, 2], [0, 3], [0, 4],  # From center to corners
            [1, 2], [2, 3], [3, 4], [4, 1]   # Around the frame
        ]

        return corners_world, edges

    # Create scene with point cloud and cameras
    scene = trimesh.Scene()

    # Add point cloud
    if len(combined_points) > 0:
        point_cloud = trimesh.PointCloud(vertices=combined_points, colors=combined_colors)
        scene.add_geometry(point_cloud, node_name="point_cloud")

    # Add camera frustums
    if cam_dict is not None:
        R_matrices = cam_dict['R']
        t_vectors = cam_dict['t']
        focals = cam_dict['focal']
        pps = cam_dict['pp']

        for i, (R, t, focal, pp) in enumerate(zip(R_matrices, t_vectors, focals, pps)):
            try:
                corners, edges = create_camera_frustum(R, t, focal, pp)

                # Create line segments for frustum
                line_vertices = []
                line_colors = []
                for edge in edges:
                    line_vertices.extend([corners[edge[0]], corners[edge[1]]])
                    line_colors.extend([[255, 0, 0, 255], [255, 0, 0, 255]])  # Red cameras

                if line_vertices:
                    # Create cylindrical meshes for each edge to represent the frustum
                    for j in range(0, len(line_vertices), 2):
                        start_point = line_vertices[j]
                        end_point = line_vertices[j+1]

                        # Create a cylinder between the two points
                        direction = end_point - start_point
                        length = np.linalg.norm(direction)

                        if length > 0:
                            # Create cylinder
                            cylinder = trimesh.creation.cylinder(radius=0.005, height=length)

                            # Align cylinder with the edge direction
                            # Default cylinder is along Z-axis, we need to rotate it
                            z_axis = np.array([0, 0, 1])
                            edge_direction = direction / length

                            # Calculate rotation to align z-axis with edge direction
                            if not np.allclose(edge_direction, z_axis):
                                if np.allclose(edge_direction, -z_axis):
                                    # 180 degree rotation around x-axis
                                    rotation_matrix = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
                                else:
                                    # General case
                                    axis = np.cross(z_axis, edge_direction)
                                    axis = axis / np.linalg.norm(axis)
                                    angle = np.arccos(np.clip(np.dot(z_axis, edge_direction), -1, 1))
                                    rotation_matrix = trimesh.transformations.rotation_matrix(angle, axis)
                            else:
                                rotation_matrix = np.eye(4)

                            # Apply rotation
                            cylinder.apply_transform(rotation_matrix)

                            # Translate to center between start and end points
                            center = (start_point + end_point) / 2
                            translation_matrix = trimesh.transformations.translation_matrix(center)
                            cylinder.apply_transform(translation_matrix)

                            # Set color to red
                            cylinder.visual.vertex_colors = [255, 0, 0, 255]

                            scene.add_geometry(cylinder, node_name=f"camera_{i}_edge_{j//2}")

            except Exception as e:
                print(f"Warning: Could not create frustum for camera {i}: {e}")
                continue

    # Export scene as GLB
    os.makedirs(outdir, exist_ok=True)
    glb_path = os.path.join(outdir, "point_cloud_with_cameras.glb")
    scene.export(glb_path)

    print(f"Point cloud with cameras exported to: {glb_path}")
    print(f"Total points exported: {len(combined_points) if len(combined_points) > 0 else 0}")
    if cam_dict is not None:
        print(f"Total cameras exported: {len(cam_dict['R'])}")


def prepare_output(outputs, outdir, revisit=1, use_pose=True):
    """
    Process inference outputs to generate point clouds and camera parameters for visualization.

    Args:
        outputs (dict): Inference outputs.
        revisit (int): Number of revisits per view.
        use_pose (bool): Whether to transform points using camera pose.

    Returns:
        tuple: (points, colors, confidence, camera parameters dictionary)
    """
    from src.dust3r.utils.camera import pose_encoding_to_camera
    from src.dust3r.post_process import estimate_focal_knowing_depth
    from src.dust3r.utils.geometry import geotrf

    # Only keep the outputs corresponding to one full pass.
    valid_length = len(outputs["pred"]) // revisit
    outputs["pred"] = outputs["pred"][-valid_length:]
    outputs["views"] = outputs["views"][-valid_length:]

    pts3ds_self_ls = [output["pts3d_in_self_view"].cpu() for output in outputs["pred"]]
    pts3ds_other   = [output["pts3d_in_other_view"].cpu() for output in outputs["pred"]]
    conf_self      = [output["conf_self"].cpu() for output in outputs["pred"]]
    conf_other     = [output["conf"].cpu() for output in outputs["pred"]]
    pts3ds_self = torch.cat(pts3ds_self_ls, 0)

    # Recover camera poses.
    pr_poses = [
        pose_encoding_to_camera(pred["camera_pose"].clone()).cpu()
        for pred in outputs["pred"]
    ]
    R_c2w = torch.cat([pr_pose[:, :3, :3] for pr_pose in pr_poses], 0)
    t_c2w = torch.cat([pr_pose[:, :3, 3] for pr_pose in pr_poses], 0)

    if use_pose:
        transformed_pts3ds_other = []
        for pose, pself in zip(pr_poses, pts3ds_self):
            transformed_pts3ds_other.append(geotrf(pose, pself.unsqueeze(0)))
        pts3ds_other = transformed_pts3ds_other
        conf_other = conf_self

    # Estimate focal length based on depth.
    B, H, W, _ = pts3ds_self.shape
    pp           = torch.tensor([W // 2, H // 2], device=pts3ds_self.device).float().repeat(B, 1)
    focal = estimate_focal_knowing_depth(pts3ds_self, pp, focal_mode="weiszfeld")

    colors = [
        0.5 * (output["img"].permute(0, 2, 3, 1) + 1.0) for output in outputs["views"]
    ]

    cam_dict = {
        "focal": focal.cpu().numpy(),
        "pp": pp.cpu().numpy(),
        "R": R_c2w.cpu().numpy(),
        "t": t_c2w.cpu().numpy(),
    }

    pts3ds_self_tosave = pts3ds_self  # B, H, W, 3
    depths_tosave = pts3ds_self_tosave[..., 2]
    pts3ds_other_tosave = torch.cat(pts3ds_other)  # B, H, W, 3
    conf_self_tosave = torch.cat(conf_self)  # B, H, W
    conf_other_tosave = torch.cat(conf_other)  # B, H, W
    colors_tosave = torch.cat(
        [
            0.5 * (output["img"].permute(0, 2, 3, 1).cpu() + 1.0)
            for output in outputs["views"]
        ]
    )  # [B, H, W, 3]
    cam2world_tosave = torch.cat(pr_poses)  # B, 4, 4
    intrinsics_tosave = (
        torch.eye(3).unsqueeze(0).repeat(cam2world_tosave.shape[0], 1, 1)
    )  # B, 3, 3
    intrinsics_tosave[:, 0, 0] = focal.detach().cpu()
    intrinsics_tosave[:, 1, 1] = focal.detach().cpu()
    intrinsics_tosave[:, 0, 2] = pp[:, 0]
    intrinsics_tosave[:, 1, 2] = pp[:, 1]

    os.makedirs(os.path.join(outdir, "depth"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "conf"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "color"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "camera"), exist_ok=True)
    for f_id in range(len(pts3ds_self)):
        depth = depths_tosave[f_id].cpu().numpy()
        conf = conf_self_tosave[f_id].cpu().numpy()
        color = colors_tosave[f_id].cpu().numpy()
        c2w = cam2world_tosave[f_id].cpu().numpy()
        intrins = intrinsics_tosave[f_id].cpu().numpy()
        np.save(os.path.join(outdir, "depth", f"{f_id:06d}.npy"), depth)
        np.save(os.path.join(outdir, "conf", f"{f_id:06d}.npy"), conf)
        iio.imwrite(
            os.path.join(outdir, "color", f"{f_id:06d}.png"),
            (color * 255).astype(np.uint8),
        )
        np.savez(
            os.path.join(outdir, "camera", f"{f_id:06d}.npz"),
            pose=c2w,
            intrinsics=intrins,
        )

    return pts3ds_other, colors, conf_other, cam_dict


def parse_seq_path(p):
    if os.path.isdir(p):
        img_paths = sorted(glob.glob(f"{p}/*"))
        tmpdirname = None
    else:
        cap = cv2.VideoCapture(p)
        if not cap.isOpened():
            raise ValueError(f"Error opening video file {p}")
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if video_fps == 0:
            cap.release()
            raise ValueError(f"Error: Video FPS is 0 for {p}")
        frame_interval = 1
        frame_indices = list(range(0, total_frames, frame_interval))
        print(
            f" - Video FPS: {video_fps}, Frame Interval: {frame_interval}, Total Frames to Read: {len(frame_indices)}"
        )
        img_paths = []
        tmpdirname = tempfile.mkdtemp()
        for i in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                break
            frame_path = os.path.join(tmpdirname, f"frame_{i}.jpg")
            cv2.imwrite(frame_path, frame)
            img_paths.append(frame_path)
        cap.release()
    return img_paths, tmpdirname


def run_inference(args):
    """
    Execute the full inference and visualization pipeline.

    Args:
        args: Parsed command-line arguments.
    """
    # Set up the computation device.
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available. Switching to CPU.")
        device = "cpu"

    # Add the checkpoint path (required for model imports in the dust3r package).
    add_path_to_dust3r(args.model_path)

    # Import model and inference functions after adding the ckpt path.
    from src.dust3r.inference import inference, inference_recurrent
    from src.dust3r.model import ARCroco3DStereo
    from viser_utils import PointCloudViewer

    # Prepare image file paths.
    img_paths, tmpdirname = parse_seq_path(args.seq_path)
    if not img_paths:
        print(f"No images found in {args.seq_path}. Please verify the path.")
        return

    print(f"Found {len(img_paths)} images in {args.seq_path}.")
    img_mask = [True] * len(img_paths)

    # Prepare input views.
    print("Preparing input views...")
    views = prepare_input(
        img_paths=img_paths,
        img_mask=img_mask,
        size=args.size,
        revisit=1,
        update=True,
    )
    if tmpdirname is not None:
        shutil.rmtree(tmpdirname)

    # Load and prepare the model.
    print(f"Loading model from {args.model_path}...")
    model = ARCroco3DStereo.from_pretrained(args.model_path).to(device)
    model.eval()

    # Run inference.
    print("Running inference...")
    start_time = time.time()
    outputs, state_args = inference(views, model, device)
    total_time = time.time() - start_time
    per_frame_time = total_time / len(views)
    print(
        f"Inference completed in {total_time:.2f} seconds (average {per_frame_time:.2f} s per frame)."
    )

    # Process outputs for visualization.
    print("Preparing output for visualization...")
    pts3ds_other, colors, conf, cam_dict = prepare_output(
        outputs, args.output_dir, 1, True
    )

    # Convert tensors to numpy arrays for visualization.
    pts3ds_to_vis = [p.cpu().numpy() for p in pts3ds_other]
    colors_to_vis = [c.cpu().numpy() for c in colors]
    edge_colors = [None] * len(pts3ds_to_vis)

    # Export to GLB if requested
    if args.export_glb:
        export_point_cloud_to_glb(
            pts3ds_other, colors, conf, cam_dict, args.output_dir, args.vis_threshold
        )

    # Create and run the point cloud viewer.
    print("Launching point cloud viewer...")
    viewer = PointCloudViewer(
        model,
        state_args,
        pts3ds_to_vis,
        colors_to_vis,
        conf,
        cam_dict,
        device=device,
        edge_color_list=edge_colors,
        show_camera=True,
        vis_threshold=args.vis_threshold,
        size = args.size
    )
    viewer.run()


def main():
    args = parse_args()
    if not args.seq_path:
        print(
            "No inputs found! Please use our gradio demo if you would like to iteractively upload inputs."
        )
        return
    else:
        run_inference(args)


if __name__ == "__main__":
    main()
