import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


LEFT_IMAGE_NAME = "rt_rectified_left.png"
DEPTH_NPY_NAME = "rt_depth_map_m.npy"
CALIBRATION_NAME = "calibration.json"
LINE_JSON_NAME = "line_measurements.json"

OUT_LINE_ONLY_PLY = "line_only_3d.ply"
OUT_LINE_OVERLAY_PLY = "line_overlay_3d.ply"
OUT_LINE_REPORT_CSV = "line_3d_report.csv"


@dataclass
class Sample:
    sample_name: str
    folder: Path
    left_image_path: Path
    depth_path: Path
    calibration_path: Path
    line_json_path: Path


def map_point_between_images(
    point_xy: Tuple[float, float],
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> Tuple[int, int]:
    if src_width <= 1 or src_height <= 1:
        return int(round(point_xy[0])), int(round(point_xy[1]))
    x_norm = float(point_xy[0]) / float(src_width - 1)
    y_norm = float(point_xy[1]) / float(src_height - 1)
    x_dst = int(round(x_norm * float(dst_width - 1)))
    y_dst = int(round(y_norm * float(dst_height - 1)))
    x_dst = max(0, min(dst_width - 1, x_dst))
    y_dst = max(0, min(dst_height - 1, y_dst))
    return x_dst, y_dst


def load_intrinsics(calibration_path: Path) -> Optional[dict]:
    if not calibration_path.exists():
        return None
    try:
        with open(calibration_path, "r", encoding="ascii") as file_obj:
            calib = json.load(file_obj)
        required = ["fx_left", "fy_left", "cx", "cy"]
        if not all(key in calib for key in required):
            return None
        return {
            "fx": float(calib["fx_left"]),
            "fy": float(calib["fy_left"]),
            "cx": float(calib["cx"]),
            "cy": float(calib["cy"]),
        }
    except Exception:
        return None


def scan_samples(input_root: Path) -> List[Sample]:
    samples: List[Sample] = []

    def make_sample(folder: Path) -> Optional[Sample]:
        left_path = folder / LEFT_IMAGE_NAME
        depth_path = folder / DEPTH_NPY_NAME
        calib_path = folder / CALIBRATION_NAME
        line_json_path = folder / LINE_JSON_NAME
        missing = []
        if not left_path.exists():
            missing.append(LEFT_IMAGE_NAME)
        if not depth_path.exists():
            missing.append(DEPTH_NPY_NAME)
        if not calib_path.exists():
            missing.append(CALIBRATION_NAME)
        if not line_json_path.exists():
            missing.append(LINE_JSON_NAME)
        if missing:
            print(f"Skipping {folder.name}: missing {', '.join(missing)}")
            return None
        return Sample(
            sample_name=folder.name if folder.name else "single_sample",
            folder=folder,
            left_image_path=left_path,
            depth_path=depth_path,
            calibration_path=calib_path,
            line_json_path=line_json_path,
        )

    if not input_root.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_root}")

    direct = make_sample(input_root)
    if direct is not None:
        return [direct]

    for child in sorted(input_root.iterdir()):
        if not child.is_dir():
            continue
        sample = make_sample(child)
        if sample is not None:
            samples.append(sample)

    return samples


def parse_lines(line_json_path: Path) -> List[dict]:
    try:
        with open(line_json_path, "r", encoding="utf-8") as file_obj:
            payload = json.load(file_obj)
    except Exception:
        return []
    lines = payload.get("lines", [])
    if not isinstance(lines, list):
        return []
    parsed = []
    for line in lines:
        if "p1" not in line or "p2" not in line or "id" not in line:
            continue
        p1 = line["p1"]
        p2 = line["p2"]
        if not (isinstance(p1, list) and isinstance(p2, list) and len(p1) == 2 and len(p2) == 2):
            continue
        parsed.append(line)
    return parsed


def point_to_3d(
    x_left: float,
    y_left: float,
    left_shape: Tuple[int, int],
    depth_map: np.ndarray,
    intrinsics: dict,
) -> Optional[np.ndarray]:
    left_h, left_w = left_shape
    depth_h, depth_w = depth_map.shape[:2]
    xd, yd = map_point_between_images((x_left, y_left), left_w, left_h, depth_w, depth_h)
    z = float(depth_map[yd, xd])
    if not np.isfinite(z) or z <= 0:
        return None
    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    cx = intrinsics["cx"]
    cy = intrinsics["cy"]
    x3 = (x_left - cx) * z / fx
    y3 = (y_left - cy) * z / fy
    return np.array([x3, y3, z], dtype=np.float64)


def sample_line_3d(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    left_shape: Tuple[int, int],
    depth_map: np.ndarray,
    intrinsics: dict,
    line_sample_count: int,
) -> Tuple[np.ndarray, float, float, int]:
    xs = np.linspace(p1[0], p2[0], line_sample_count)
    ys = np.linspace(p1[1], p2[1], line_sample_count)
    points = []
    for x, y in zip(xs, ys):
        p3d = point_to_3d(x, y, left_shape, depth_map, intrinsics)
        if p3d is not None:
            points.append(p3d)

    if not points:
        return np.zeros((0, 3), dtype=np.float32), float("nan"), float("nan"), 0

    points_np = np.asarray(points, dtype=np.float64)
    endpoint_m = float(np.linalg.norm(points_np[-1] - points_np[0])) if len(points_np) >= 2 else 0.0
    arc_m = 0.0
    if len(points_np) >= 2:
        diffs = points_np[1:] - points_np[:-1]
        arc_m = float(np.linalg.norm(diffs, axis=1).sum())
    return points_np.astype(np.float32), endpoint_m, arc_m, int(len(points_np))


def build_surface_cloud(
    left_bgr: np.ndarray,
    depth_map: np.ndarray,
    intrinsics: dict,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = left_bgr.shape[:2]
    xs = np.arange(0, w, stride, dtype=np.int32)
    ys = np.arange(0, h, stride, dtype=np.int32)
    xv, yv = np.meshgrid(xs, ys)
    x_flat = xv.reshape(-1)
    y_flat = yv.reshape(-1)

    points = []
    colors = []
    for x, y in zip(x_flat, y_flat):
        p3d = point_to_3d(float(x), float(y), (h, w), depth_map, intrinsics)
        if p3d is None:
            continue
        points.append(p3d)
        bgr = left_bgr[y, x]
        colors.append([int(bgr[2]), int(bgr[1]), int(bgr[0])])  # RGB

    if not points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    return np.asarray(points, dtype=np.float32), np.asarray(colors, dtype=np.uint8)


def write_ply(output_path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    with open(output_path, "w", encoding="ascii") as file_obj:
        file_obj.write("ply\n")
        file_obj.write("format ascii 1.0\n")
        file_obj.write(f"element vertex {len(points)}\n")
        file_obj.write("property float x\n")
        file_obj.write("property float y\n")
        file_obj.write("property float z\n")
        file_obj.write("property uchar red\n")
        file_obj.write("property uchar green\n")
        file_obj.write("property uchar blue\n")
        file_obj.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(points, colors):
            file_obj.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def process_sample(sample: Sample, line_sample_count: int, surface_stride: int) -> None:
    left_bgr = cv2.imread(str(sample.left_image_path), cv2.IMREAD_COLOR)
    if left_bgr is None:
        print(f"Skipping {sample.sample_name}: failed to load {LEFT_IMAGE_NAME}")
        return
    depth_map = np.load(sample.depth_path)
    intrinsics = load_intrinsics(sample.calibration_path)
    if intrinsics is None:
        print(f"Skipping {sample.sample_name}: invalid calibration.json")
        return
    lines = parse_lines(sample.line_json_path)
    if not lines:
        print(f"Skipping {sample.sample_name}: no valid lines in {LINE_JSON_NAME}")
        return

    line_points_all: List[np.ndarray] = []
    line_colors_all: List[np.ndarray] = []
    report_rows = []

    for line in lines:
        line_id = int(line["id"])
        p1 = (float(line["p1"][0]), float(line["p1"][1]))
        p2 = (float(line["p2"][0]), float(line["p2"][1]))
        points_3d, endpoint_m, arc_m, valid_count = sample_line_3d(
            p1=p1,
            p2=p2,
            left_shape=left_bgr.shape[:2],
            depth_map=depth_map,
            intrinsics=intrinsics,
            line_sample_count=line_sample_count,
        )
        if len(points_3d) == 0:
            valid_ratio = 0.0
        else:
            valid_ratio = valid_count / float(line_sample_count)

        if len(points_3d) > 0:
            line_points_all.append(points_3d)
            # red line points
            line_colors_all.append(np.tile(np.array([[255, 32, 32]], dtype=np.uint8), (len(points_3d), 1)))

        report_rows.append(
            {
                "line_id": line_id,
                "x1": int(round(p1[0])),
                "y1": int(round(p1[1])),
                "x2": int(round(p2[0])),
                "y2": int(round(p2[1])),
                "sample_count": int(line_sample_count),
                "valid_depth_count": int(valid_count),
                "valid_depth_ratio": float(valid_ratio),
                "endpoint_mm_recomputed": "" if not np.isfinite(endpoint_m) else float(endpoint_m * 1000.0),
                "arc_mm_recomputed": "" if not np.isfinite(arc_m) else float(arc_m * 1000.0),
            }
        )

    if not line_points_all:
        print(f"Skipping {sample.sample_name}: all lines invalid in 3D (depth unavailable on sampled points)")
        return

    line_points = np.vstack(line_points_all).astype(np.float32)
    line_colors = np.vstack(line_colors_all).astype(np.uint8)

    # line-only ply
    line_only_path = sample.folder / OUT_LINE_ONLY_PLY
    write_ply(line_only_path, line_points, line_colors)

    # overlay ply (surface + lines)
    surf_points, surf_colors = build_surface_cloud(
        left_bgr=left_bgr,
        depth_map=depth_map,
        intrinsics=intrinsics,
        stride=max(1, int(surface_stride)),
    )
    if len(surf_points) > 0:
        overlay_points = np.vstack([surf_points, line_points]).astype(np.float32)
        overlay_colors = np.vstack([surf_colors, line_colors]).astype(np.uint8)
    else:
        overlay_points = line_points
        overlay_colors = line_colors

    line_overlay_path = sample.folder / OUT_LINE_OVERLAY_PLY
    write_ply(line_overlay_path, overlay_points, overlay_colors)

    report_path = sample.folder / OUT_LINE_REPORT_CSV
    with open(report_path, "w", encoding="ascii", newline="") as file_obj:
        writer = csv.DictWriter(
            file_obj,
            fieldnames=[
                "line_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "sample_count",
                "valid_depth_count",
                "valid_depth_ratio",
                "endpoint_mm_recomputed",
                "arc_mm_recomputed",
            ],
        )
        writer.writeheader()
        for row in report_rows:
            writer.writerow(row)

    print(
        f"[{sample.sample_name}] saved: "
        f"{OUT_LINE_ONLY_PLY}, {OUT_LINE_OVERLAY_PLY}, {OUT_LINE_REPORT_CSV}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export user-drawn wavelength lines to 3D PLY for geometry validation."
    )
    parser.add_argument("--input_root", type=str, required=True, help="Root folder or single sample folder.")
    parser.add_argument(
        "--line_sample_count",
        type=int,
        default=120,
        help="Sample count along each 2D line when lifting to 3D.",
    )
    parser.add_argument(
        "--surface_stride",
        type=int,
        default=4,
        help="Surface point sampling stride in pixels for overlay point cloud.",
    )
    args = parser.parse_args()

    if args.line_sample_count < 2:
        raise ValueError("--line_sample_count must be >= 2.")
    if args.surface_stride < 1:
        raise ValueError("--surface_stride must be >= 1.")

    root = Path(args.input_root).resolve()
    samples = scan_samples(root)
    if not samples:
        print("No valid samples found.")
        return

    print(f"Total valid samples: {len(samples)}")
    for sample in samples:
        process_sample(
            sample=sample,
            line_sample_count=args.line_sample_count,
            surface_stride=args.surface_stride,
        )


if __name__ == "__main__":
    main()

