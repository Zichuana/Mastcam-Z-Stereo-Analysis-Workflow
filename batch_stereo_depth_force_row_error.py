import argparse
import json
from pathlib import Path

import cv2
import numpy as np

RECTIFY_FLAGS = cv2.CALIB_ZERO_DISPARITY
RECTIFY_ALPHA = 0.4
SGBM_MIN_DISPARITY = 0
SGBM_DISP12_MAX_DIFF = 2
SGBM_UNIQUENESS_RATIO = 5
SGBM_SPECKLE_WINDOW_SIZE = 0


def empty_row_stats(match_count=0):
    """Return a consistent empty stats block."""
    return {
        "match_count": int(match_count),
        "mean_abs_row_diff": np.nan,
        "median_abs_row_diff": np.nan,
        "max_abs_row_diff": np.nan,
        "mean_signed_row_diff": np.nan,
        "median_signed_row_diff": np.nan,
        "mean_signed_col_diff": np.nan,
        "median_signed_col_diff": np.nan,
        "positive_col_ratio": np.nan,
        "negative_col_ratio": np.nan,
    }


def choose_pair_images(pair_dir):
    """Choose the best available stereo image pair from one result folder."""
    candidates = [
        ("left_corrected.png", "right_corrected.png", "corrected"),
        ("left.png", "right.png", "raw"),
        ("undistorted_left.png", "undistorted_right.png", "legacy_undistorted"),
    ]

    for left_name, right_name, variant in candidates:
        left_path = pair_dir / left_name
        right_path = pair_dir / right_name
        if left_path.exists() and right_path.exists():
            return left_path, right_path, variant

    return None, None, None


def find_result_pairs(root_dir):
    """Find stereo pairs and required per-pair parameter files."""
    root = Path(root_dir)
    pairs = []

    print(f"\nScanning result folders in: {root}")

    direct_left, direct_right, direct_variant = choose_pair_images(root)
    direct_calibration = root / "calibration.json"
    direct_r = root / "R.txt"
    direct_t = root / "T.txt"
    if (
        direct_left is not None
        and direct_right is not None
        and direct_calibration.exists()
        and direct_r.exists()
        and direct_t.exists()
    ):
        pair_name = root.name if root.name else "single_pair"
        pairs.append((pair_name, direct_left, direct_right, direct_calibration, direct_r, direct_t, root))
        print(f"  - Found stereo result pair directly in root: {pair_name} ({direct_variant})")
        return pairs

    for pair_dir in sorted(root.iterdir()):
        if not pair_dir.is_dir():
            continue

        left_path, right_path, image_variant = choose_pair_images(pair_dir)
        calibration_path = pair_dir / "calibration.json"
        r_path = pair_dir / "R.txt"
        t_path = pair_dir / "T.txt"
        if (
            left_path is not None
            and right_path is not None
            and calibration_path.exists()
            and r_path.exists()
            and t_path.exists()
        ):
            pairs.append(
                (pair_dir.name, left_path, right_path, calibration_path, r_path, t_path, pair_dir)
            )
            print(f"  - Found stereo result pair: {pair_dir.name} ({image_variant})")
        else:
            missing = []
            if left_path is None or right_path is None:
                missing.append("stereo image pair")
            if not calibration_path.exists():
                missing.append("calibration.json")
            if not r_path.exists():
                missing.append("R.txt")
            if not t_path.exists():
                missing.append("T.txt")
            print(f"  - Skipping {pair_dir.name}: missing {', '.join(missing)}.")

    return pairs


def build_camera_matrix(fx, fy, cx, cy):
    """Build a 3x3 pinhole camera matrix."""
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def load_pair_calibration(calibration_path):
    """Load left/right intrinsics from one pair calibration.json."""
    with open(calibration_path, "r", encoding="ascii") as file_obj:
        calib = json.load(file_obj)

    required_keys = ["fx_left", "fy_left", "fx_right", "fy_right", "cx", "cy"]
    missing = [key for key in required_keys if key not in calib]
    if missing:
        raise KeyError(f"Missing keys in {calibration_path.name}: {', '.join(missing)}")

    k_left = build_camera_matrix(
        float(calib["fx_left"]),
        float(calib["fy_left"]),
        float(calib["cx"]),
        float(calib["cy"]),
    )
    k_right = build_camera_matrix(
        float(calib["fx_right"]),
        float(calib["fy_right"]),
        float(calib["cx"]),
        float(calib["cy"]),
    )
    return k_left, k_right


def load_rotation_matrix(rotation_path):
    """Load a 3x3 rotation matrix from R.txt."""
    rotation = np.loadtxt(rotation_path, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 rotation matrix in {rotation_path.name}, got {rotation.shape}")
    return rotation


def load_translation_vector(translation_path):
    """Load a 3-vector translation from T.txt."""
    translation = np.loadtxt(translation_path, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64).reshape(-1)
    if translation.size != 3:
        raise ValueError(
            f"Expected 3 translation values in {translation_path.name}, got {translation.size}"
        )
    return translation


def compute_row_disparity_stats(left_bgr, right_bgr):
    """Estimate row disparity statistics from ORB feature matches."""
    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=4000)
    kp_left, des_left = orb.detectAndCompute(left_gray, None)
    kp_right, des_right = orb.detectAndCompute(right_gray, None)

    if des_left is None or des_right is None or len(kp_left) < 8 or len(kp_right) < 8:
        return empty_row_stats()

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(des_left, des_right, k=2)
    good_matches = [m for m, n in knn_matches if m.distance < 0.75 * n.distance]

    if len(good_matches) < 8:
        return empty_row_stats(match_count=len(good_matches))

    src_pts = np.float32([kp_left[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_right[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    _, mask = cv2.findFundamentalMat(src_pts, dst_pts, cv2.FM_RANSAC, 1.0, 0.99)

    if mask is None:
        inlier_src = src_pts[:, 0, :]
        inlier_dst = dst_pts[:, 0, :]
    else:
        inlier_mask = mask.ravel().astype(bool)
        inlier_src = src_pts[inlier_mask, 0, :]
        inlier_dst = dst_pts[inlier_mask, 0, :]

    if len(inlier_src) == 0:
        return empty_row_stats()

    signed_row_diff = inlier_src[:, 1] - inlier_dst[:, 1]
    signed_col_diff = inlier_src[:, 0] - inlier_dst[:, 0]
    abs_row_diff = np.abs(signed_row_diff)

    return {
        "match_count": int(len(inlier_src)),
        "mean_abs_row_diff": float(np.mean(abs_row_diff)),
        "median_abs_row_diff": float(np.median(abs_row_diff)),
        "max_abs_row_diff": float(np.max(abs_row_diff)),
        "mean_signed_row_diff": float(np.mean(signed_row_diff)),
        "median_signed_row_diff": float(np.median(signed_row_diff)),
        "mean_signed_col_diff": float(np.mean(signed_col_diff)),
        "median_signed_col_diff": float(np.median(signed_col_diff)),
        "positive_col_ratio": float(np.mean(signed_col_diff > 0)),
        "negative_col_ratio": float(np.mean(signed_col_diff < 0)),
    }


def rectify_stereo_pair(left_bgr, right_bgr, k_left, k_right, rotation, translation):
    """Rectify a stereo pair with independent left/right intrinsics."""
    height, width = left_bgr.shape[:2]
    image_size = (width, height)
    zero_distortion = np.zeros((5, 1), dtype=np.float64)

    r1, r2, p1, p2, q_matrix, _, _ = cv2.stereoRectify(
        cameraMatrix1=k_left,
        distCoeffs1=zero_distortion,
        cameraMatrix2=k_right,
        distCoeffs2=zero_distortion,
        imageSize=image_size,
        R=rotation,
        T=translation,
        flags=RECTIFY_FLAGS,
        alpha=RECTIFY_ALPHA,
    )

    left_map_x, left_map_y = cv2.initUndistortRectifyMap(
        cameraMatrix=k_left,
        distCoeffs=zero_distortion,
        R=r1,
        newCameraMatrix=p1,
        size=image_size,
        m1type=cv2.CV_32FC1,
    )
    right_map_x, right_map_y = cv2.initUndistortRectifyMap(
        cameraMatrix=k_right,
        distCoeffs=zero_distortion,
        R=r2,
        newCameraMatrix=p2,
        size=image_size,
        m1type=cv2.CV_32FC1,
    )

    rectified_left = cv2.remap(left_bgr, left_map_x, left_map_y, interpolation=cv2.INTER_LINEAR)
    rectified_right = cv2.remap(right_bgr, right_map_x, right_map_y, interpolation=cv2.INTER_LINEAR)
    return rectified_left, rectified_right, q_matrix


def clamp_num_disparities(requested_num_disparities, image_width):
    """Clamp StereoSGBM search range to a valid multiple of 16."""
    max_num_disparities = max(16, (image_width // 16 - 1) * 16)
    actual_num_disparities = min(requested_num_disparities, max_num_disparities)
    actual_num_disparities = max(16, actual_num_disparities)
    if actual_num_disparities % 16 != 0:
        actual_num_disparities = (actual_num_disparities // 16) * 16
    return actual_num_disparities


def compute_disparity(left_bgr, right_bgr, num_disparities, block_size):
    """Compute a dense disparity map using StereoSGBM."""
    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    left_gray = cv2.equalizeHist(left_gray)
    right_gray = cv2.equalizeHist(right_gray)

    stereo = cv2.StereoSGBM_create(
        minDisparity=SGBM_MIN_DISPARITY,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=SGBM_DISP12_MAX_DIFF,
        uniquenessRatio=SGBM_UNIQUENESS_RATIO,
        speckleWindowSize=SGBM_SPECKLE_WINDOW_SIZE,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
    disparity[disparity <= 0] = np.nan
    return disparity


def normalize_disparity_for_visualization(disparity):
    """Normalize disparity into an 8-bit image for visualization."""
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


def save_disparity_visualization(disparity, output_path):
    """Save an 8-bit disparity visualization."""
    vis = normalize_disparity_for_visualization(disparity)
    cv2.imwrite(str(output_path), vis)


def save_disparity_pseudocolor(disparity, output_path):
    """Save a pseudocolor disparity visualization."""
    vis = normalize_disparity_for_visualization(disparity)
    vis_color = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    cv2.imwrite(str(output_path), vis_color)


def save_depth_visualization(depth_m, output_path, max_depth_m):
    """Save a depth visualization where closer points appear brighter."""
    valid = np.isfinite(depth_m) & (depth_m > 0) & (depth_m <= max_depth_m)
    vis = np.zeros(depth_m.shape, dtype=np.uint8)
    if np.any(valid):
        normalized = 1.0 - (depth_m[valid] / max_depth_m)
        vis[valid] = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(output_path), vis)


def reproject_to_3d(reference_bgr, disparity, q_matrix, max_depth_m):
    """Reproject disparity into a colored point cloud using the left rectified image colors."""
    disparity_for_reprojection = disparity.copy()
    disparity_for_reprojection[~np.isfinite(disparity_for_reprojection)] = 0.0

    points_3d = cv2.reprojectImageTo3D(disparity_for_reprojection, q_matrix)
    raw_depth_m = points_3d[:, :, 2]
    valid_disparity = np.isfinite(disparity) & (disparity > 0)
    finite_depth = valid_disparity & np.isfinite(raw_depth_m)

    # Some RT conventions yield a Q matrix whose valid depths are all negative.
    # Flip the reconstructed coordinate frame back to a forward-facing one.
    if np.any(finite_depth):
        positive_depth_count = np.count_nonzero(raw_depth_m[finite_depth] > 0)
        negative_depth_count = np.count_nonzero(raw_depth_m[finite_depth] < 0)
        if positive_depth_count == 0 and negative_depth_count > 0:
            points_3d = -points_3d
            raw_depth_m = -raw_depth_m

    depth_m = raw_depth_m.astype(np.float32)
    valid = valid_disparity
    valid &= np.isfinite(depth_m) & (depth_m > 0) & (depth_m <= max_depth_m)

    points = points_3d[valid].astype(np.float32)
    colors = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)[valid]
    depth_m[~valid] = np.nan
    return depth_m, points, colors


def write_ply(output_path, points, colors):
    """Write an ASCII PLY point cloud with RGB colors."""
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(points)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
    )

    with open(output_path, "w", encoding="ascii") as file_obj:
        file_obj.write(header + "\n")
        for (x, y, z), (r, g, b) in zip(points, colors):
            file_obj.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def write_stats_block(file_obj, title, stats):
    """Write one stats block."""
    file_obj.write(f"{title}\n")
    file_obj.write(f"match_count={stats['match_count']}\n")
    file_obj.write(f"mean_abs_row_diff={stats['mean_abs_row_diff']:.6f}\n")
    file_obj.write(f"median_abs_row_diff={stats['median_abs_row_diff']:.6f}\n")
    file_obj.write(f"max_abs_row_diff={stats['max_abs_row_diff']:.6f}\n")
    file_obj.write(f"mean_signed_row_diff={stats['mean_signed_row_diff']:.6f}\n")
    file_obj.write(f"median_signed_row_diff={stats['median_signed_row_diff']:.6f}\n")
    file_obj.write(f"mean_signed_col_diff={stats['mean_signed_col_diff']:.6f}\n")
    file_obj.write(f"median_signed_col_diff={stats['median_signed_col_diff']:.6f}\n")
    file_obj.write(f"positive_col_ratio={stats['positive_col_ratio']:.6f}\n")
    file_obj.write(f"negative_col_ratio={stats['negative_col_ratio']:.6f}\n")
    file_obj.write("col_diff_definition=x_left-x_right\n\n")


def save_row_error_report(output_path, input_stats, rt_stats):
    """Write row disparity statistics before and after RT rectification."""
    with open(output_path, "w", encoding="ascii") as file_obj:
        write_stats_block(file_obj, "input_pair", input_stats)
        write_stats_block(file_obj, "after_rt_rectification", rt_stats)


def save_parameter_report(
    output_path,
    pair_name,
    left_path,
    right_path,
    calibration_path,
    r_path,
    t_path,
    image_shape_hw,
    requested_num_disparities,
    actual_num_disparities,
    block_size,
    max_depth_m,
):
    """Save parameters used for RT rectification and disparity estimation."""
    height, width = image_shape_hw
    with open(output_path, "w", encoding="ascii") as file_obj:
        file_obj.write(f"pair_name={pair_name}\n")
        file_obj.write(f"left_image={left_path}\n")
        file_obj.write(f"right_image={right_path}\n")
        file_obj.write(f"calibration_json={calibration_path}\n")
        file_obj.write(f"rotation_file={r_path}\n")
        file_obj.write(f"translation_file={t_path}\n")
        file_obj.write(f"image_width={width}\n")
        file_obj.write(f"image_height={height}\n")
        file_obj.write(f"rectify_flags={RECTIFY_FLAGS}\n")
        file_obj.write(f"rectify_alpha={RECTIFY_ALPHA}\n")
        file_obj.write(f"sgbm_minDisparity={SGBM_MIN_DISPARITY}\n")
        file_obj.write(f"sgbm_numDisparities_requested={requested_num_disparities}\n")
        file_obj.write(f"sgbm_numDisparities_used={actual_num_disparities}\n")
        file_obj.write(f"sgbm_blockSize={block_size}\n")
        file_obj.write(f"sgbm_P1={8 * block_size * block_size}\n")
        file_obj.write(f"sgbm_P2={32 * block_size * block_size}\n")
        file_obj.write(f"sgbm_disp12MaxDiff={SGBM_DISP12_MAX_DIFF}\n")
        file_obj.write(f"sgbm_uniquenessRatio={SGBM_UNIQUENESS_RATIO}\n")
        file_obj.write(f"sgbm_speckleWindowSize={SGBM_SPECKLE_WINDOW_SIZE}\n")
        file_obj.write("sgbm_mode=STEREO_SGBM_MODE_SGBM_3WAY\n")
        file_obj.write(f"max_depth_m={max_depth_m}\n")


def process_pair(
    pair_name,
    left_path,
    right_path,
    calibration_path,
    r_path,
    t_path,
    output_dir,
    num_disparities,
    block_size,
    max_depth_m,
):
    print(f"\n{'=' * 80}\nProcessing stereo pair: {pair_name}\n{'=' * 80}")

    left_bgr = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left_bgr is None or right_bgr is None:
        print("Error: failed to load stereo images. Skipping.")
        return

    if left_bgr.shape[:2] != right_bgr.shape[:2]:
        print("Error: left/right image shapes do not match. Skipping.")
        return

    k_left, k_right = load_pair_calibration(calibration_path)
    rotation = load_rotation_matrix(r_path)
    translation = load_translation_vector(t_path)

    input_stats = compute_row_disparity_stats(left_bgr, right_bgr)
    rectified_left, rectified_right, q_matrix = rectify_stereo_pair(
        left_bgr=left_bgr,
        right_bgr=right_bgr,
        k_left=k_left,
        k_right=k_right,
        rotation=rotation,
        translation=translation,
    )
    rt_stats = compute_row_disparity_stats(rectified_left, rectified_right)

    actual_num_disparities = clamp_num_disparities(num_disparities, rectified_left.shape[1])
    disparity = compute_disparity(
        left_bgr=rectified_left,
        right_bgr=rectified_right,
        num_disparities=actual_num_disparities,
        block_size=block_size,
    )
    depth_m, points, colors = reproject_to_3d(
        reference_bgr=rectified_left,
        disparity=disparity,
        q_matrix=q_matrix,
        max_depth_m=max_depth_m,
    )

    rectified_left_path = output_dir / "rt_rectified_left.png"
    rectified_right_path = output_dir / "rt_rectified_right.png"
    disparity_npy_path = output_dir / "rt_disparity_map.npy"
    disparity_vis_path = output_dir / "rt_disparity_map.png"
    disparity_color_path = output_dir / "rt_disparity_map_color.png"
    depth_npy_path = output_dir / "rt_depth_map_m.npy"
    depth_vis_path = output_dir / "rt_depth_map.png"
    ply_path = output_dir / "rt_point_cloud.ply"
    row_error_path = output_dir / "rt_row_disparity_stats.txt"
    parameter_report_path = output_dir / "rt_parameters.txt"

    cv2.imwrite(str(rectified_left_path), rectified_left)
    cv2.imwrite(str(rectified_right_path), rectified_right)
    np.save(disparity_npy_path, disparity)
    save_disparity_visualization(disparity, disparity_vis_path)
    save_disparity_pseudocolor(disparity, disparity_color_path)
    np.save(depth_npy_path, depth_m)
    save_depth_visualization(depth_m, depth_vis_path, max_depth_m=max_depth_m)
    write_ply(str(ply_path), points, colors)
    save_row_error_report(row_error_path, input_stats, rt_stats)
    save_parameter_report(
        output_path=parameter_report_path,
        pair_name=pair_name,
        left_path=str(left_path),
        right_path=str(right_path),
        calibration_path=str(calibration_path),
        r_path=str(r_path),
        t_path=str(t_path),
        image_shape_hw=rectified_left.shape[:2],
        requested_num_disparities=num_disparities,
        actual_num_disparities=actual_num_disparities,
        block_size=block_size,
        max_depth_m=max_depth_m,
    )

    print(
        "Row disparity | "
        f"input mean={input_stats['mean_abs_row_diff']:.3f}px, "
        f"rt mean={rt_stats['mean_abs_row_diff']:.3f}px"
    )
    print(
        "Horizontal sign | "
        f"mean(x_left-x_right)={rt_stats['mean_signed_col_diff']:.3f}px, "
        f"positive_ratio={rt_stats['positive_col_ratio']:.3f}, "
        f"negative_ratio={rt_stats['negative_col_ratio']:.3f}"
    )
    print(f"StereoSGBM num_disparities used: {actual_num_disparities}")
    print(f"Valid 3D points: {len(points)}")
    print(f"Point cloud saved to: {ply_path}")
    print(f"Parameter report saved to: {parameter_report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch RT rectification, disparity, depth, and point-cloud export."
    )
    parser.add_argument(
        "--input_root",
        type=str,
        default="output",
        help="Either a root folder containing per-pair subdirectories, or a single folder that directly contains a stereo pair plus calibration.json, R.txt, and T.txt.",
    )
    parser.add_argument(
        "--num_disparities",
        type=int,
        default=256,
        help="Search range for StereoSGBM. Must be divisible by 16; values larger than image width are clamped.",
    )
    parser.add_argument("--block_size", type=int, default=9, help="StereoSGBM block size. Must be odd.")
    parser.add_argument(
        "--max_depth_m",
        type=float,
        default=1000.0,
        help="Maximum depth kept for point cloud export and depth visualization.",
    )
    args = parser.parse_args()

    if args.block_size % 2 == 0 or args.block_size < 3:
        raise ValueError("--block_size must be an odd integer >= 3.")

    result_pairs = find_result_pairs(args.input_root)
    if not result_pairs:
        print("No valid result folders found.")
        return

    for pair_name, left_path, right_path, calibration_path, r_path, t_path, output_dir in result_pairs:
        process_pair(
            pair_name=pair_name,
            left_path=left_path,
            right_path=right_path,
            calibration_path=calibration_path,
            r_path=r_path,
            t_path=t_path,
            output_dir=output_dir,
            num_disparities=args.num_disparities,
            block_size=args.block_size,
            max_depth_m=args.max_depth_m,
        )

    print(f"\n{'=' * 80}\nRT stereo processing complete.\n{'=' * 80}")


if __name__ == "__main__":
    main()
