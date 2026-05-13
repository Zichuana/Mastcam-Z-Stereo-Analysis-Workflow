import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


# - n 下一样本
# - p 上一样本
# - s 保存当前样本
# - u 撤销最后一条线
# - c 清空当前样本线
# - q 退出
# - h 帮助

LEFT_IMAGE_NAME = "rt_rectified_left.png"
DISPARITY_NPY_NAME = "rt_disparity_map.npy"
DEPTH_NPY_NAME = "rt_depth_map_m.npy"
CALIBRATION_NAME = "calibration.json"

RESULT_JSON_NAME = "line_measurements.json"
RESULT_CSV_NAME = "line_measurements.csv"
RESULT_LEFT_OVERLAY_NAME = "line_measurements_overlay_left.png"
RESULT_DISP_OVERLAY_NAME = "line_measurements_overlay_disp.png"
TITLE_FONT_SCALE = 1.3
LABEL_FONT_SCALE = 0.9
HELP_FONT_SCALE = 0.9


@dataclass
class Sample:
    sample_name: str
    folder: Path
    left_image_path: Path
    disparity_path: Path
    depth_path: Path
    calibration_path: Path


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


def normalize_disparity_for_visualization(disparity: np.ndarray) -> np.ndarray:
    valid = np.isfinite(disparity)
    vis = np.zeros(disparity.shape, dtype=np.uint8)
    if np.any(valid):
        valid_disp = disparity[valid]
        disp_min = np.min(valid_disp)
        disp_max = np.max(valid_disp)
        if disp_max > disp_min:
            scaled = (disparity - disp_min) / (disp_max - disp_min)
            vis[valid] = np.clip(scaled[valid] * 255.0, 0, 255).astype(np.uint8)
        else:
            vis[valid] = 255
    return vis


def load_intrinsics(calibration_path: Path) -> Optional[dict]:
    if not calibration_path.exists():
        return None
    try:
        with open(calibration_path, "r", encoding="ascii") as f:
            calib = json.load(f)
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

    def build_sample(folder: Path) -> Optional[Sample]:
        left = folder / LEFT_IMAGE_NAME
        disp = folder / DISPARITY_NPY_NAME
        depth = folder / DEPTH_NPY_NAME
        missing = []
        if not left.exists():
            missing.append(LEFT_IMAGE_NAME)
        if not disp.exists():
            missing.append(DISPARITY_NPY_NAME)
        if not depth.exists():
            missing.append(DEPTH_NPY_NAME)
        if missing:
            print(f"Skipping {folder.name}: missing {', '.join(missing)}")
            return None
        return Sample(
            sample_name=folder.name if folder.name else "single_sample",
            folder=folder,
            left_image_path=left,
            disparity_path=disp,
            depth_path=depth,
            calibration_path=folder / CALIBRATION_NAME,
        )

    if not input_root.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_root}")

    direct = build_sample(input_root)
    if direct is not None:
        print(f"Found single sample: {direct.sample_name}")
        return [direct]

    for child in sorted(input_root.iterdir()):
        if not child.is_dir():
            continue
        sample = build_sample(child)
        if sample is not None:
            print(f"Found sample: {sample.sample_name}")
            samples.append(sample)

    return samples


def color_for_line(line_id: int) -> Tuple[int, int, int]:
    _ = line_id
    return 255, 0, 0


def compute_metric_lengths(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    left_image_shape: Tuple[int, int],
    depth_map: np.ndarray,
    intrinsics: Optional[dict],
    sample_count: int,
) -> Tuple[float, float, float, int, int]:
    if intrinsics is None:
        return float("nan"), float("nan"), 0.0, sample_count, 0

    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    cx = intrinsics["cx"]
    cy = intrinsics["cy"]
    left_h, left_w = left_image_shape
    depth_h, depth_w = depth_map.shape[:2]

    def to_3d(x: float, y: float) -> Optional[np.ndarray]:
        xd, yd = map_point_between_images(
            point_xy=(x, y),
            src_width=left_w,
            src_height=left_h,
            dst_width=depth_w,
            dst_height=depth_h,
        )
        z = float(depth_map[yd, xd])
        if not np.isfinite(z) or z <= 0:
            return None
        x3 = (x - cx) * z / fx
        y3 = (y - cy) * z / fy
        return np.array([x3, y3, z], dtype=np.float64)

    xs = np.linspace(p1[0], p2[0], sample_count)
    ys = np.linspace(p1[1], p2[1], sample_count)

    points_3d = []
    valid_count = 0
    for x, y in zip(xs, ys):
        point_3d = to_3d(x, y)
        points_3d.append(point_3d)
        if point_3d is not None:
            valid_count += 1

    arc_length_m = 0.0
    last = None
    for point in points_3d:
        if point is None:
            last = None
            continue
        if last is not None:
            arc_length_m += float(np.linalg.norm(point - last))
        last = point

    endpoint_distance_m = float("nan")
    p1_3d = to_3d(p1[0], p1[1])
    p2_3d = to_3d(p2[0], p2[1])
    if p1_3d is not None and p2_3d is not None:
        endpoint_distance_m = float(np.linalg.norm(p2_3d - p1_3d))

    valid_ratio = valid_count / float(sample_count) if sample_count > 0 else 0.0
    return endpoint_distance_m, arc_length_m, valid_ratio, sample_count, valid_count


def make_line_record(
    line_id: int,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    left_image_shape: Tuple[int, int],
    depth_map: np.ndarray,
    intrinsics: Optional[dict],
    sample_count: int,
) -> dict:
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    pixel_length = float(np.hypot(dx, dy))
    endpoint_distance_m, arc_length_m, valid_ratio, sample_n, valid_n = compute_metric_lengths(
        p1=p1,
        p2=p2,
        left_image_shape=left_image_shape,
        depth_map=depth_map,
        intrinsics=intrinsics,
        sample_count=sample_count,
    )
    endpoint_distance_mm = (
        float(endpoint_distance_m * 1000.0) if np.isfinite(endpoint_distance_m) else None
    )
    arc_length_mm = float(arc_length_m * 1000.0) if np.isfinite(arc_length_m) else None
    return {
        "id": int(line_id),
        "p1": [int(p1[0]), int(p1[1])],
        "p2": [int(p2[0]), int(p2[1])],
        "pixel_length": pixel_length,
        "metric_endpoint_mm": endpoint_distance_mm,
        "metric_arc_mm": arc_length_mm,
        "valid_depth_ratio": float(valid_ratio),
        "sample_count": int(sample_n),
        "valid_depth_count": int(valid_n),
    }


def draw_lines(
    image_bgr: np.ndarray,
    lines: List[dict],
    title: str,
    source_size: Tuple[int, int],
    title_font_scale: float,
    label_font_scale: float,
) -> np.ndarray:
    canvas = image_bgr.copy()
    src_h, src_w = source_size
    dst_h, dst_w = canvas.shape[:2]

    cv2.putText(
        canvas,
        title,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        title_font_scale,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    for line in lines:
        line_id = line["id"]
        p1 = map_point_between_images(tuple(line["p1"]), src_w, src_h, dst_w, dst_h)
        p2 = map_point_between_images(tuple(line["p2"]), src_w, src_h, dst_w, dst_h)
        color = color_for_line(line_id)
        cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, p1, 4, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 4, color, -1, cv2.LINE_AA)
        mx = int((p1[0] + p2[0]) * 0.5)
        my = int((p1[1] + p2[1]) * 0.5)
        endpoint_mm = line.get("metric_endpoint_mm")
        arc_mm = line.get("metric_arc_mm")
        if endpoint_mm is None or arc_mm is None:
            label = f"L{line_id} | {line['pixel_length']:.1f}px | mm=N/A"
        else:
            label = (
                f"L{line_id} | {line['pixel_length']:.1f}px | "
                f"end={endpoint_mm:.1f}mm arc={arc_mm:.1f}mm"
            )
        cv2.putText(
            canvas,
            label,
            (mx + 8, my - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            label_font_scale,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def load_existing_lines(sample_folder: Path) -> List[dict]:
    result_json = sample_folder / RESULT_JSON_NAME
    if not result_json.exists():
        return []
    try:
        with open(result_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        lines = data.get("lines", [])
        if isinstance(lines, list):
            for line in lines:
                if "metric_endpoint_mm" not in line:
                    if line.get("metric_endpoint_m") is not None:
                        line["metric_endpoint_mm"] = float(line["metric_endpoint_m"]) * 1000.0
                    elif line.get("metric_length_m") is not None:
                        line["metric_endpoint_mm"] = float(line["metric_length_m"]) * 1000.0
                    else:
                        line["metric_endpoint_mm"] = None
                if "metric_arc_mm" not in line:
                    if line.get("metric_arc_m") is not None:
                        line["metric_arc_mm"] = float(line["metric_arc_m"]) * 1000.0
                    elif line.get("metric_length_m") is not None:
                        line["metric_arc_mm"] = float(line["metric_length_m"]) * 1000.0
                    else:
                        line["metric_arc_mm"] = None
            return lines
    except Exception:
        pass
    return []


def save_results(
    sample: Sample,
    left_image_bgr: np.ndarray,
    disparity_vis_bgr: np.ndarray,
    lines: List[dict],
):
    left_overlay = draw_lines(
        image_bgr=left_image_bgr,
        lines=lines,
        title=f"{sample.sample_name} | LEFT",
        source_size=left_image_bgr.shape[:2],
        title_font_scale=1.0,
        label_font_scale=0.7,
    )
    disp_overlay = draw_lines(
        image_bgr=disparity_vis_bgr,
        lines=lines,
        title=f"{sample.sample_name} | DISPARITY",
        source_size=left_image_bgr.shape[:2],
        title_font_scale=1.0,
        label_font_scale=0.7,
    )

    left_out = sample.folder / RESULT_LEFT_OVERLAY_NAME
    disp_out = sample.folder / RESULT_DISP_OVERLAY_NAME
    json_out = sample.folder / RESULT_JSON_NAME
    csv_out = sample.folder / RESULT_CSV_NAME

    cv2.imwrite(str(left_out), left_overlay)
    cv2.imwrite(str(disp_out), disp_overlay)

    payload = {
        "sample_name": sample.sample_name,
        "folder": str(sample.folder),
        "left_image": str(sample.left_image_path),
        "disparity_npy": str(sample.disparity_path),
        "depth_npy": str(sample.depth_path),
        "metric_unit": "mm",
        "line_count": len(lines),
        "lines": lines,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(csv_out, "w", encoding="ascii", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "x1",
                "y1",
                "x2",
                "y2",
                "pixel_length",
                "metric_endpoint_mm",
                "metric_arc_mm",
                "valid_depth_ratio",
                "sample_count",
                "valid_depth_count",
            ]
        )
        for line in lines:
            writer.writerow(
                [
                    line["id"],
                    line["p1"][0],
                    line["p1"][1],
                    line["p2"][0],
                    line["p2"][1],
                    f"{line['pixel_length']:.6f}",
                    "" if line["metric_endpoint_mm"] is None else f"{line['metric_endpoint_mm']:.6f}",
                    "" if line["metric_arc_mm"] is None else f"{line['metric_arc_mm']:.6f}",
                    f"{line['valid_depth_ratio']:.6f}",
                    line["sample_count"],
                    line["valid_depth_count"],
                ]
            )

    print(f"Saved: {left_out.name}, {disp_out.name}, {json_out.name}, {csv_out.name}")


class InteractionState:
    def __init__(self):
        self.lines: List[dict] = []
        self.pending_start: Optional[Tuple[int, int]] = None
        self.cursor_xy: Optional[Tuple[int, int]] = None
        self.unsaved = False
        self.display_scale = 1.0
        self.left_width = 0
        self.height = 0


def build_display_image(
    sample_name: str,
    left_bgr: np.ndarray,
    disp_bgr: np.ndarray,
    state: InteractionState,
) -> np.ndarray:
    left_overlay = draw_lines(
        image_bgr=left_bgr,
        lines=state.lines,
        title=f"{sample_name} | LEFT",
        source_size=left_bgr.shape[:2],
        title_font_scale=TITLE_FONT_SCALE,
        label_font_scale=LABEL_FONT_SCALE,
    )
    disp_overlay = draw_lines(
        image_bgr=disp_bgr,
        lines=state.lines,
        title=f"{sample_name} | DISPARITY",
        source_size=left_bgr.shape[:2],
        title_font_scale=TITLE_FONT_SCALE,
        label_font_scale=LABEL_FONT_SCALE,
    )

    if state.pending_start is not None and state.cursor_xy is not None:
        temp_color = (255, 255, 255)
        cv2.line(left_overlay, state.pending_start, state.cursor_xy, temp_color, 1, cv2.LINE_AA)

    combined = np.hstack([left_overlay, disp_overlay])
    help_text = "LMB: draw line | RMB: cancel | n/p: next/prev | s: save | u: undo | c: clear | q: quit"
    cv2.putText(
        combined,
        help_text,
        (20, combined.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        HELP_FONT_SCALE,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return combined


def main():
    parser = argparse.ArgumentParser(
        description="OpenCV interactive line measurement on RT-left and disparity maps."
    )
    parser.add_argument("--input_root", type=str, required=True, help="Root folder or single sample folder.")
    parser.add_argument(
        "--sample_count_for_length",
        type=int,
        default=120,
        help="Number of points sampled along each line for metric length integration.",
    )
    parser.add_argument(
        "--max_display_width",
        type=int,
        default=1800,
        help="Max display width. Combined view is downscaled if needed.",
    )
    parser.add_argument(
        "--max_display_height",
        type=int,
        default=1000,
        help="Max display height. Combined view is downscaled if needed.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Load existing line_measurements.json if present.",
    )
    args = parser.parse_args()

    root = Path(args.input_root).resolve()
    samples = scan_samples(root)
    if not samples:
        print("No valid samples found.")
        return

    print(f"Total valid samples: {len(samples)}")
    print("If calibration.json is missing or invalid, metric length will be saved as N/A.")

    window_name = "Interactive Line Measure"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    state = InteractionState()
    current_index = 0
    current_sample = None
    left_bgr = None
    disp_vis_bgr = None
    depth_map = None
    intrinsics = None

    def load_sample(sample_index: int):
        nonlocal current_sample, left_bgr, disp_vis_bgr, depth_map, intrinsics

        sample = samples[sample_index]
        print(f"\nLoading sample [{sample_index + 1}/{len(samples)}]: {sample.sample_name}")

        left = cv2.imread(str(sample.left_image_path), cv2.IMREAD_COLOR)
        if left is None:
            raise RuntimeError(f"Failed to load left image: {sample.left_image_path}")
        disparity = np.load(sample.disparity_path)
        depth = np.load(sample.depth_path)
        if disparity.shape[:2] != left.shape[:2]:
            print(
                f"Info: disparity shape differs in {sample.sample_name}: "
                f"{disparity.shape[:2]} vs {left.shape[:2]}; line overlay will be coordinate-mapped."
            )
        if depth.shape[:2] != left.shape[:2]:
            print(
                f"Info: depth shape differs in {sample.sample_name}: "
                f"{depth.shape[:2]} vs {left.shape[:2]}; metric sampling will be coordinate-mapped."
            )

        disp_vis = cv2.applyColorMap(normalize_disparity_for_visualization(disparity), cv2.COLORMAP_TURBO)
        intr = load_intrinsics(sample.calibration_path)
        if intr is None:
            print(f"Warning: calibration.json missing/invalid for {sample.sample_name}, metric length will be N/A.")

        state.lines = load_existing_lines(sample.folder) if args.resume else []
        state.pending_start = None
        state.cursor_xy = None
        state.unsaved = False
        state.left_width = left.shape[1]
        state.height = left.shape[0]

        current_sample = sample
        left_bgr = left
        disp_vis_bgr = disp_vis
        depth_map = depth
        intrinsics = intr

    def save_current():
        if current_sample is None:
            return
        save_results(
            sample=current_sample,
            left_image_bgr=left_bgr,
            disparity_vis_bgr=disp_vis_bgr,
            lines=state.lines,
        )
        state.unsaved = False

    def mouse_callback(event, x, y, _flags, _param):
        if current_sample is None:
            return

        if state.display_scale <= 0:
            return

        x_orig = int(round(x / state.display_scale))
        y_orig = int(round(y / state.display_scale))

        if x_orig < 0 or y_orig < 0 or x_orig >= state.left_width or y_orig >= state.height:
            state.cursor_xy = None
            return

        state.cursor_xy = (x_orig, y_orig)

        if event == cv2.EVENT_RBUTTONDOWN:
            state.pending_start = None
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if state.pending_start is None:
                state.pending_start = (x_orig, y_orig)
            else:
                p1 = state.pending_start
                p2 = (x_orig, y_orig)
                state.pending_start = None
                line_id = len(state.lines) + 1
                record = make_line_record(
                    line_id=line_id,
                    p1=p1,
                    p2=p2,
                    left_image_shape=left_bgr.shape[:2],
                    depth_map=depth_map,
                    intrinsics=intrinsics,
                    sample_count=args.sample_count_for_length,
                )
                state.lines.append(record)
                state.unsaved = True
                endpoint_mm = record["metric_endpoint_mm"]
                arc_mm = record["metric_arc_mm"]
                endpoint_text = "N/A" if endpoint_mm is None else f"{endpoint_mm:.1f}mm"
                arc_text = "N/A" if arc_mm is None else f"{arc_mm:.1f}mm"
                print(
                    f"Added L{line_id}: pixel={record['pixel_length']:.2f}px, "
                    f"endpoint={endpoint_text}, arc={arc_text}, "
                    f"valid_depth_ratio={record['valid_depth_ratio']:.2f}"
                )

    cv2.setMouseCallback(window_name, mouse_callback)

    load_sample(current_index)

    while True:
        base = build_display_image(
            sample_name=current_sample.sample_name,
            left_bgr=left_bgr,
            disp_bgr=disp_vis_bgr,
            state=state,
        )

        scale_w = args.max_display_width / float(base.shape[1])
        scale_h = args.max_display_height / float(base.shape[0])
        scale = min(1.0, scale_w, scale_h)
        state.display_scale = scale
        if scale < 1.0:
            display = cv2.resize(
                base,
                (int(round(base.shape[1] * scale)), int(round(base.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            display = base

        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key == 255:
            continue
        if key == ord("q"):
            if state.unsaved:
                save_current()
            break
        if key == ord("s"):
            save_current()
            continue
        if key == ord("u"):
            if state.lines:
                removed = state.lines.pop()
                state.unsaved = True
                print(f"Undo L{removed['id']}")
            continue
        if key == ord("c"):
            state.lines = []
            state.pending_start = None
            state.unsaved = True
            print("Cleared all lines for current sample.")
            continue
        if key == ord("n"):
            if state.unsaved:
                save_current()
            current_index = (current_index + 1) % len(samples)
            load_sample(current_index)
            continue
        if key == ord("p"):
            if state.unsaved:
                save_current()
            current_index = (current_index - 1 + len(samples)) % len(samples)
            load_sample(current_index)
            continue
        if key == ord("h"):
            print("LMB draw | RMB cancel pending | s save | u undo | c clear | n next | p prev | q quit")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
