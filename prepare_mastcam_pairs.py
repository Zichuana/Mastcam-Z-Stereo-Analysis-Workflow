import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

# - --input_root
#   - 输入根目录。
#   - 工具会递归扫描这个目录下所有图片文件，寻找 Mastcam-Z 左右图。
#   - 识别规则是文件名前缀：
#     - ZLF_... 认为是左图
#     - ZRF_... 认为是右图

# - --output_root
#   - 输出根目录。
#   - 工具会在这里创建很多子文件夹，每个子文件夹对应一对左右图。
#   - 每个子文件夹里会生成：
#     - left.png
#     - right.png
#     - left_corrected.png
#     - right_corrected.png
#     - calibration.json
#     - pair_meta.json

# - --json_root
#   - 焦距标定 JSON 的目录。
#   - 默认值是 mastcam_z_standard_json
#   - 工具会根据文件名里的焦距码自动选择对应 JSON，比如：
#     - 1100 -> 110.json
#     - 0340 -> 34.json
#     - 0260 -> 26.json

# - --correction_mode
#   - 控制是否做“矫正图”输出。
#   - 可选值：
#     - none
#     - pinhole

# - --distortion_json
#   - 可选的畸变参数 JSON。
#   - 用于按焦距档位、左右相机读取 k1/k2。
#   - p1 / p2 / k3 默认补成 0。

# - --overwrite
#   - 可选开关。
#   - 如果输出子目录已经存在，默认会报错。
#   - 加上这个参数后，会覆盖已有的同名输出子目录。

# - --fail_on_missing_json
#   - 可选开关。
#   - 如果某一对图解析出了焦距档位，但在 json_root 里找不到对应的 JSON：
#     - 默认行为：跳过这对并继续处理其他对
#     - 加上这个参数后：直接报错停止

# --correction_mode 两种模式的区别
# - --correction_mode none
#   - 不做矫正
#   - left_corrected.png 和 left.png 一样
#   - right_corrected.png 和 right.png 一样
#   - 适合你先整理数据、统一命名、拷贝 JSON
# - --correction_mode pinhole
#   - 走针孔模型处理流程
#   - 左右图会分别使用 calibration.json 里的：
#     - fx_left / fy_left
#     - fx_right / fy_right
#   - 畸变参数优先从 distortion_json 中按焦距档位读取 k1/k2
#   - p1 / p2 / k3 默认按 0 处理
#   - 如果当前没有可用的 k1/k2，脚本会回退成“校正图等于原图”，并在 pair_meta.json 里写明原因


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
LEFT_PREFIX = ("ZLF_", "ZL0_")
RIGHT_PREFIX = ("ZRF_", "ZR0_")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare Mastcam-Z stereo pairs into per-pair folders with standardized "
            "left/right filenames and optional pinhole-model correction."
        )
    )
    parser.add_argument(
        "--input_root",
        type=str,
        required=True,
        help="Root directory to recursively scan for Mastcam-Z images.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Directory where prepared pair subfolders will be created.",
    )
    parser.add_argument(
        "--json_root",
        type=str,
        default="mastcam_z_standard_json",
        help="Directory containing nominal focal calibration JSON files such as 26.json and 110.json.",
    )
    parser.add_argument(
        "--distortion_json",
        type=str,
        default="mastcam_z_data.json",
        help=(
            "Optional JSON file containing per-side, per-focal distortion terms. "
            "Expected structure: left_camera/right_camera -> nominal focal -> k1/k2."
        ),
    )
    parser.add_argument(
        "--correction_mode",
        type=str,
        default="none",
        choices=["none", "pinhole"],
        help="Image correction mode. 'none' copies originals; 'pinhole' uses per-side pinhole intrinsics.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing pair output directory if it already exists.",
    )
    parser.add_argument(
        "--fail_on_missing_json",
        action="store_true",
        help="Stop with an error if a nominal focal JSON file cannot be found.",
    )
    return parser.parse_args()


def iter_image_files(root_dir):
    root = Path(root_dir)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            yield path


def detect_side_and_pair_key(image_path):
    name_upper = image_path.name.upper()
    stem = image_path.stem
    if name_upper.startswith(LEFT_PREFIX):
        return "left", stem[len(LEFT_PREFIX) :]
    if name_upper.startswith(RIGHT_PREFIX):
        return "right", stem[len(RIGHT_PREFIX) :]
    return None, None


def scan_pairs(input_root):
    pairs = {}
    ignored = []

    for image_path in iter_image_files(input_root):
        side, pair_key = detect_side_and_pair_key(image_path)
        if side is None:
            ignored.append(str(image_path))
            continue

        entry = pairs.setdefault(pair_key, {"left": None, "right": None})
        if entry[side] is not None:
            raise RuntimeError(f"Duplicate {side} image for pair '{pair_key}': {image_path}")
        entry[side] = image_path

    complete_pairs = []
    incomplete_pairs = []
    for pair_key, entry in sorted(pairs.items()):
        if entry["left"] and entry["right"]:
            complete_pairs.append((pair_key, entry["left"], entry["right"]))
        else:
            incomplete_pairs.append((pair_key, entry["left"], entry["right"]))

    return complete_pairs, incomplete_pairs, ignored


def parse_nominal_focal_from_name(path_obj):
    suffix = path_obj.stem.upper().rsplit("_", 1)[-1]
    if len(suffix) < 4 or not suffix[:4].isdigit():
        raise ValueError(f"Could not parse nominal focal code from filename: {path_obj.name}")

    focal_code = suffix[:4]
    focal_value = int(focal_code)
    if focal_value % 10 != 0:
        raise ValueError(f"Unexpected nominal focal code '{focal_code}' in: {path_obj.name}")

    nominal = str(focal_value // 10)
    return nominal, focal_code


def load_calibration_json(json_root, nominal_focal):
    json_path = Path(json_root) / f"{nominal_focal}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Calibration JSON not found: {json_path}")

    with open(json_path, "r", encoding="ascii") as file_obj:
        data = json.load(file_obj)
    return data, json_path


def load_distortion_config(distortion_json):
    if distortion_json is None:
        return None, None

    json_path = Path(distortion_json)
    if not json_path.exists():
        return None, json_path

    with open(json_path, "r", encoding="ascii") as file_obj:
        data = json.load(file_obj)
    return data, json_path


def build_camera_matrix(calib, side):
    fx = float(calib[f"fx_{side}"])
    fy = float(calib[f"fy_{side}"])
    cx = float(calib["cx"])
    cy = float(calib["cy"])
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def extract_dist_coeffs(calib, side, nominal_focal, distortion_config):
    if distortion_config is not None:
        camera_key = f"{side}_camera"
        camera_block = distortion_config.get(camera_key, {})
        focal_block = camera_block.get(str(nominal_focal))
        if focal_block is not None:
            k1 = float(focal_block.get("k1", 0.0))
            k2 = float(focal_block.get("k2", 0.0))
            coeffs = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
            return coeffs, f"distortion_json:{camera_key}/{nominal_focal}"

    list_key = f"dist_coeffs_{side}"
    if list_key in calib:
        coeffs = np.asarray(calib[list_key], dtype=np.float64).reshape(-1)
        return coeffs, f"json:{list_key}"

    prefixed_keys = [f"k1_{side}", f"k2_{side}", f"p1_{side}", f"p2_{side}", f"k3_{side}"]
    if all(key in calib for key in prefixed_keys):
        coeffs = np.array([calib[key] for key in prefixed_keys], dtype=np.float64)
        return coeffs, "json:k1_k2_p1_p2_k3"

    generic_keys = ["k1", "k2", "p1", "p2", "k3"]
    if all(key in calib for key in generic_keys):
        coeffs = np.array([calib[key] for key in generic_keys], dtype=np.float64)
        return coeffs, "json:k1_k2_p1_p2_k3_shared"

    coeffs = np.zeros(5, dtype=np.float64)
    return coeffs, "default_zero"


def correct_image_pinhole(image, camera_matrix, dist_coeffs):
    if np.allclose(dist_coeffs, 0.0):
        return image.copy(), False
    corrected = cv2.undistort(image, camera_matrix, dist_coeffs)
    return corrected, True


def write_image(image, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError(f"Failed to write image: {output_path}")


def copy_file(src_path, dst_path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)


def prepare_pair_output_dir(pair_dir, overwrite):
    if pair_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {pair_dir}. Use --overwrite to replace it."
            )
        shutil.rmtree(pair_dir)
    pair_dir.mkdir(parents=True, exist_ok=True)


def process_pair(
    pair_key,
    left_path,
    right_path,
    output_root,
    json_root,
    distortion_config,
    distortion_config_path,
    correction_mode,
    overwrite,
):
    nominal_left, focal_code_left = parse_nominal_focal_from_name(left_path)
    nominal_right, focal_code_right = parse_nominal_focal_from_name(right_path)
    if nominal_left != nominal_right:
        raise RuntimeError(
            f"Left/right nominal focal mismatch for pair '{pair_key}': "
            f"{left_path.name} -> {nominal_left}, {right_path.name} -> {nominal_right}"
        )

    calib, calib_src_path = load_calibration_json(json_root, nominal_left)
    pair_dir = Path(output_root) / pair_key
    prepare_pair_output_dir(pair_dir, overwrite=overwrite)

    left_image = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right_image = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left_image is None or right_image is None:
        raise RuntimeError(f"Failed to load images for pair '{pair_key}'")

    if left_image.shape[:2] != right_image.shape[:2]:
        raise RuntimeError(
            f"Image size mismatch for pair '{pair_key}': {left_image.shape[:2]} vs {right_image.shape[:2]}"
        )

    left_output = pair_dir / "left.png"
    right_output = pair_dir / "right.png"
    left_corrected_output = pair_dir / "left_corrected.png"
    right_corrected_output = pair_dir / "right_corrected.png"
    calib_output = pair_dir / "calibration.json"

    copy_file(left_path, left_output)
    copy_file(right_path, right_output)
    copy_file(calib_src_path, calib_output)

    correction_applied = False
    correction_note = "correction disabled"
    left_dist_source = "not_used"
    right_dist_source = "not_used"

    if correction_mode == "none":
        copy_file(left_path, left_corrected_output)
        copy_file(right_path, right_corrected_output)
    else:
        left_k = build_camera_matrix(calib, "left")
        right_k = build_camera_matrix(calib, "right")
        left_dist, left_dist_source = extract_dist_coeffs(
            calib=calib,
            side="left",
            nominal_focal=nominal_left,
            distortion_config=distortion_config,
        )
        right_dist, right_dist_source = extract_dist_coeffs(
            calib=calib,
            side="right",
            nominal_focal=nominal_left,
            distortion_config=distortion_config,
        )
        left_corrected, left_applied = correct_image_pinhole(left_image, left_k, left_dist)
        right_corrected, right_applied = correct_image_pinhole(right_image, right_k, right_dist)
        correction_applied = bool(left_applied or right_applied)
        if correction_applied:
            correction_note = (
                "pinhole correction applied using k1/k2 from distortion_json or calibration.json; "
                "p1/p2/k3 were treated as 0 when not provided"
            )
        else:
            correction_note = (
                "pinhole mode requested but no non-zero distortion coefficients were available; "
                "corrected outputs match originals"
            )
        write_image(left_corrected, left_corrected_output)
        write_image(right_corrected, right_corrected_output)

    metadata = {
        "pair_name": pair_key,
        "left_source": str(left_path.resolve()),
        "right_source": str(right_path.resolve()),
        "nominal_focal": nominal_left,
        "focal_code_left": focal_code_left,
        "focal_code_right": focal_code_right,
        "calibration_json_source": str(calib_src_path.resolve()),
        "calibration_json_local": "calibration.json",
        "distortion_json_source": (
            None if distortion_config_path is None else str(distortion_config_path.resolve())
        ),
        "correction_mode": correction_mode,
        "correction_applied": correction_applied,
        "correction_note": correction_note,
        "image_width": int(left_image.shape[1]),
        "image_height": int(left_image.shape[0]),
        "intrinsics": {
            "fx_left": float(calib["fx_left"]),
            "fy_left": float(calib["fy_left"]),
            "fx_right": float(calib["fx_right"]),
            "fy_right": float(calib["fy_right"]),
            "cx": float(calib["cx"]),
            "cy": float(calib["cy"]),
            "baseline_mm": float(calib["baseline_mm"]),
        },
        "distortion_source": {
            "left": left_dist_source,
            "right": right_dist_source,
        },
        "outputs": {
            "left": "left.png",
            "right": "right.png",
            "left_corrected": "left_corrected.png",
            "right_corrected": "right_corrected.png",
            "calibration_json": "calibration.json",
        },
    }

    meta_path = pair_dir / "pair_meta.json"
    with open(meta_path, "w", encoding="ascii") as file_obj:
        json.dump(metadata, file_obj, indent=2)

    print(
        f"Prepared pair '{pair_key}' | focal={nominal_left} | "
        f"mode={correction_mode} | corrected={correction_applied}"
    )


def main():
    args = parse_args()
    distortion_config, distortion_config_path = load_distortion_config(args.distortion_json)

    complete_pairs, incomplete_pairs, ignored = scan_pairs(args.input_root)
    print(f"Scanned input root: {Path(args.input_root).resolve()}")
    print(f"Complete pairs found: {len(complete_pairs)}")
    print(f"Incomplete pairs skipped: {len(incomplete_pairs)}")
    print(f"Non-Mastcam images ignored: {len(ignored)}")
    if distortion_config_path is None:
        print("Distortion JSON: not provided")
    elif distortion_config is None:
        print(f"Distortion JSON not found, will fall back to calibration.json fields: {distortion_config_path}")
    else:
        print(f"Using distortion JSON: {distortion_config_path.resolve()}")

    for pair_key, left_path, right_path in incomplete_pairs:
        print(
            f"Skipping incomplete pair '{pair_key}': "
            f"left={left_path is not None}, right={right_path is not None}"
        )

    if not complete_pairs:
        print("No complete Mastcam-Z pairs found.")
        return

    processed_count = 0
    error_count = 0
    for pair_key, left_path, right_path in complete_pairs:
        try:
            process_pair(
                pair_key=pair_key,
                left_path=left_path,
                right_path=right_path,
                output_root=args.output_root,
                json_root=args.json_root,
                distortion_config=distortion_config,
                distortion_config_path=distortion_config_path,
                correction_mode=args.correction_mode,
                overwrite=args.overwrite,
            )
            processed_count += 1
        except Exception as exc:
            error_count += 1
            print(f"Error processing pair '{pair_key}': {exc}")
            if isinstance(exc, FileNotFoundError) and args.fail_on_missing_json:
                raise

    print("\nPreparation complete.")
    print(f"Successfully prepared pairs: {processed_count}")
    print(f"Pairs with errors: {error_count}")


if __name__ == "__main__":
    main()
