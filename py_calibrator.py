import argparse
import cv2
import json
import kornia as K
import kornia.feature as KF
import numpy as np
import torch
from pathlib import Path
from scipy.spatial.transform import Rotation


def new_calibration(u, ud, K_left, K_right, t_norm):
    p_l = np.linalg.inv(K_left) @ u #
    p_r = np.linalg.inv(K_right) @ ud
    N = u.shape[1]
    cost_last = 100
    R_L = Rotation.from_rotvec([0.0,0.0,0.0]).as_matrix()
    R_R = Rotation.from_rotvec([-0.1,0.0,0.0]).as_matrix()
    I2 = np.array([0, 1, 0])
    I3 = np.array([0, 0, 1])
    c = 1e-3
    mu = 1e-2
    H = np.zeros((6, 6))
    b = np.zeros(6)
    I = np.eye(6)
    dd = 0
    for _ in range(100):
        cost = 0
        H.fill(0)
        b.fill(0)
        for i in range(N+1):
            if(i==N):
                xx = R_R@np.transpose(I3)
                X = np.array([[0,-xx[2],xx[1]],[xx[2],0,-xx[0]],[-xx[1],xx[0],0]])
                J = np.concatenate((np.zeros(3) ,I2 @ X ))
                err = R_R[1,2]
            if(i<N):
                x = np.array(p_l[:, i])
                x_1 = np.array(p_r[:, i])
                err = ((I2 @ R_L @ x)/(I3 @ R_L @ x)) - ((I2 @ R_R @ x_1)/(I3 @ R_R @ x_1))
                xx_l = R_L @ x
                xx_r = R_R @ x_1
                X = -np.array([[0,-xx_l[2],xx_l[1]],[xx_l[2],0,-xx_l[0]],[-xx_l[1],xx_l[0],0]])
                X_1 = -np.array([[0,-xx_r[2],xx_r[1]],[xx_r[2],0,-xx_r[0]],[-xx_r[1],xx_r[0],0]])
                x_l_3 = I3 @ R_L @ x
                x_l_2 = I2 @ R_L @ x
                x_r_3 = I3 @ R_R @ x_1
                x_r_2 = I2 @ R_R @ x_1
                J_1 = (I2 @ X *x_l_3 - I3 @ X * x_l_2) / (x_l_3**2)
                J_2 = -(I2 @ X_1 *x_r_3 - I3 @ X_1 *x_r_2) / (x_r_3**2)
                J = np.concatenate((J_1, J_2))
            dH = np.array([[J[0]*J[0],J[0]*J[1],J[0]*J[2],J[0]*J[3],J[0]*J[4],J[0]*J[5]],
                        [J[1]*J[0],J[1]*J[1],J[1]*J[2],J[1]*J[3],J[1]*J[4],J[1]*J[5]],
                        [J[2]*J[0],J[2]*J[1],J[2]*J[2],J[2]*J[3],J[2]*J[4],J[2]*J[5]],
                        [J[3]*J[0],J[3]*J[1],J[3]*J[2],J[3]*J[3],J[3]*J[4],J[3]*J[5]],
                        [J[4]*J[0],J[4]*J[1],J[4]*J[2],J[4]*J[3],J[4]*J[4],J[4]*J[5]],
                        [J[5]*J[0],J[5]*J[1],J[5]*J[2],J[5]*J[3],J[5]*J[4],J[5]*J[5]]])
            if np.linalg.norm(err) < c:
                H += dH
                b += -np.transpose(J) * err
                cost += np.dot(err, err)
            else:
                H += (c / np.linalg.norm(err)) * dH
                b += -np.transpose(J) * (c / np.linalg.norm(err)) * err
                cost += c**2

        d = np.linalg.pinv(H + mu * I) @ b
        d_l = d[:3]
        d_r = d[3:]
        R_L = Rotation.from_rotvec(d_l).as_matrix() @ R_L
        R_R = Rotation.from_rotvec(d_r).as_matrix() @ R_R

        R = np.transpose(R_R) @ R_L
        t = t_norm * np.array([R_R[0, 0], R_R[0, 1], R_R[0, 2]]).reshape(3, 1)
        
        if (cost - cost_last) * (cost - cost_last) / (cost_last * cost_last) < 1e-6:
            break

        if np.linalg.norm(cost_last - cost) < 0.05 * dd :
            mu = mu * 1.2
        if cost_last < cost :
            mu = mu *2

        dd = np.linalg.norm(cost_last - cost)
        cost_last = cost
        print(cost)
        print(R)
        
    R = np.transpose(R_R) @ R_L
    t = t_norm * np.array([R_R[0, 0], R_R[0, 1], R_R[0, 2]]).reshape(3, 1)
    print(t)
    return R,t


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


def choose_pair_images(pair_dir, image_variant):
    """Choose which left/right images to use from a prepared sample folder."""
    candidates = []
    if image_variant == "corrected":
        candidates = [("left_corrected.png", "right_corrected.png", "corrected")]
    elif image_variant == "raw":
        candidates = [("left.png", "right.png", "raw")]
    else:
        candidates = [
            ("left_corrected.png", "right_corrected.png", "corrected"),
            ("left.png", "right.png", "raw"),
            ("undistorted_left.png", "undistorted_right.png", "legacy_undistorted"),
        ]

    for left_name, right_name, used_variant in candidates:
        left_path = pair_dir / left_name
        right_path = pair_dir / right_name
        if left_path.exists() and right_path.exists():
            return left_path, right_path, used_variant

    return None, None, None


def find_result_pairs(input_root, image_variant):
    """Find prepared stereo sample folders and their calibration JSON files."""
    root = Path(input_root)
    pairs = []

    print(f"\nScanning prepared pair folders in: {root}")

    direct_calibration = root / "calibration.json"
    direct_left, direct_right, direct_variant = choose_pair_images(root, image_variant)
    if direct_calibration.exists() and direct_left is not None and direct_right is not None:
        pair_name = root.name if root.name else "single_pair"
        pairs.append((pair_name, direct_left, direct_right, direct_calibration, root, direct_variant))
        print(f"  - Found prepared pair directly in root: {pair_name} ({direct_variant})")
        return pairs

    for pair_dir in sorted(root.iterdir()):
        if not pair_dir.is_dir():
            continue

        calib_path = pair_dir / "calibration.json"
        left_path, right_path, used_variant = choose_pair_images(pair_dir, image_variant)
        if calib_path.exists() and left_path is not None and right_path is not None:
            pairs.append((pair_dir.name, left_path, right_path, calib_path, pair_dir, used_variant))
            print(f"  - Found prepared pair: {pair_dir.name} ({used_variant})")
        else:
            print(f"  - Skipping {pair_dir.name}: calibration.json or image pair not found.")

    return pairs


def load_pair_calibration(calibration_path):
    """Load per-pair intrinsics and baseline from calibration.json."""
    with open(calibration_path, "r", encoding="ascii") as file_obj:
        calib = json.load(file_obj)

    required_keys = [
        "fx_left",
        "fy_left",
        "fx_right",
        "fy_right",
        "cx",
        "cy",
    ]
    missing = [key for key in required_keys if key not in calib]
    if missing:
        raise KeyError(f"Missing keys in {calibration_path.name}: {', '.join(missing)}")

    if "baseline_mm" in calib:
        baseline_m = float(calib["baseline_mm"]) / 1000.0
    elif "baseline_m" in calib:
        baseline_m = float(calib["baseline_m"])
    else:
        raise KeyError(f"Missing baseline_mm/baseline_m in {calibration_path.name}")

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
    return k_left, k_right, baseline_m, calib


def extract_inlier_matches(left_path, right_path, matcher):
    """Extract geometrically verified correspondences for one stereo pair."""
    imleft = K.io.load_image(str(left_path), K.io.ImageLoadType.RGB32)[None, ...]
    imright = K.io.load_image(str(right_path), K.io.ImageLoadType.RGB32)[None, ...]
    input_dict = {
        "image0": K.color.rgb_to_grayscale(imleft),
        "image1": K.color.rgb_to_grayscale(imright),
    }

    with torch.inference_mode():
        correspondences = matcher(input_dict)

    mkpts0 = correspondences["keypoints0"].cpu().numpy()
    mkpts1 = correspondences["keypoints1"].cpu().numpy()
    confidence = correspondences["confidence"].cpu().numpy()

    if len(mkpts0) < 8:
        return None

    _, inliers = cv2.findFundamentalMat(mkpts0, mkpts1, cv2.USAC_MAGSAC, 0.5, 0.999, 100000)
    if inliers is None:
        return None

    inlier_mask = inliers.ravel().astype(bool)
    mkpts0_inliers = mkpts0[inlier_mask]
    mkpts1_inliers = mkpts1[inlier_mask]
    conf_inliers = confidence[inlier_mask]
    if len(mkpts0_inliers) < 8:
        return None

    return {
        "keypoints_left": mkpts0_inliers,
        "keypoints_right": mkpts1_inliers,
        "confidence": conf_inliers,
        "raw_match_count": int(len(mkpts0)),
        "inlier_count": int(len(mkpts0_inliers)),
    }


def save_match_visualization(output_path, left_path, right_path, match_info, max_matches_to_draw):
    """Save a visualization of the inlier matches used for RT estimation."""
    if match_info is None or match_info["inlier_count"] == 0:
        return

    left_bgr = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left_bgr is None or right_bgr is None:
        return

    left_points = match_info["keypoints_left"]
    right_points = match_info["keypoints_right"]
    confidence = match_info["confidence"]
    if len(left_points) == 0:
        return

    sorted_indices = np.argsort(-confidence)
    selected_indices = sorted_indices[: min(len(sorted_indices), max_matches_to_draw)]
    left_points = left_points[selected_indices]
    right_points = right_points[selected_indices]

    left_keypoints = [cv2.KeyPoint(float(point[0]), float(point[1]), 6) for point in left_points]
    right_keypoints = [cv2.KeyPoint(float(point[0]), float(point[1]), 6) for point in right_points]
    matches = [cv2.DMatch(i, i, 0.0) for i in range(len(selected_indices))]

    vis = cv2.drawMatches(
        left_bgr,
        left_keypoints,
        right_bgr,
        right_keypoints,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    summary_text = (
        f"inliers shown: {len(selected_indices)}/{match_info['inlier_count']} | "
        f"raw matches: {match_info['raw_match_count']}"
    )
    cv2.putText(
        vis,
        summary_text,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), vis)


def save_rotation_matrix(output_path, rotation_matrix):
    """Save a 3x3 rotation matrix to a text file."""
    with open(output_path, "w", encoding="ascii") as file_obj:
        for row in rotation_matrix:
            file_obj.write(" ".join(f"{value:.10f}" for value in row) + "\n")


def save_translation_vector(output_path, translation_vector):
    """Save a 3x1 translation vector to a text file."""
    with open(output_path, "w", encoding="ascii") as file_obj:
        for value in translation_vector.reshape(-1):
            file_obj.write(f"{value:.10f}\n")


def save_pair_summary(output_path, pair_name, status, image_variant, calibration_path, message, match_info=None):
    """Save a short per-sample summary text file."""
    with open(output_path, "w", encoding="ascii") as file_obj:
        file_obj.write(f"pair_name={pair_name}\n")
        file_obj.write(f"status={status}\n")
        file_obj.write(f"image_variant={image_variant}\n")
        file_obj.write(f"calibration_json={calibration_path}\n")
        file_obj.write(f"message={message}\n")
        if match_info is not None:
            file_obj.write(f"raw_match_count={match_info['raw_match_count']}\n")
            file_obj.write(f"inlier_count={match_info['inlier_count']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Estimate per-sample stereo extrinsics R and T from prepared pair folders."
    )
    parser.add_argument(
        "--input_root",
        type=str,
        default="output",
        help="Root folder containing prepared sample subdirectories, or a single prepared sample folder.",
    )
    parser.add_argument(
        "--image_variant",
        type=str,
        default="auto",
        choices=["auto", "corrected", "raw"],
        help="Which prepared images to use. 'auto' prefers corrected images, then raw images.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Maximum number of sample folders to process. Use 0 to process all samples.",
    )
    parser.add_argument(
        "--min_inliers",
        type=int,
        default=8,
        help="Minimum number of verified matches required to attempt calibration for one sample.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing R.txt and T.txt files in sample folders.",
    )
    parser.add_argument(
        "--match_vis_max",
        type=int,
        default=200,
        help="Maximum number of inlier matches to draw in the saved RT visualization.",
    )
    args = parser.parse_args()

    pairs = find_result_pairs(args.input_root, args.image_variant)
    if not pairs:
        raise RuntimeError("No valid prepared sample folders were found in the input root.")

    matcher = KF.LoFTR(pretrained="outdoor")
    selected_pairs = pairs if args.max_samples <= 0 else pairs[: args.max_samples]
    success_count = 0
    failure_count = 0

    for pair_name, left_path, right_path, calibration_path, pair_dir, used_variant in selected_pairs:
        print(f"\nProcessing sample: {pair_name}")
        print(f"  - Image variant: {used_variant}")

        r_output_path = pair_dir / "R.txt"
        t_output_path = pair_dir / "T.txt"
        summary_output_path = pair_dir / "rt_status.txt"
        match_vis_output_path = pair_dir / "rt_inlier_matches.png"
        if not args.overwrite and r_output_path.exists() and t_output_path.exists():
            print("  - Skipping: R.txt and T.txt already exist. Use --overwrite to replace them.")
            continue

        try:
            k_left, k_right, baseline_m, _ = load_pair_calibration(calibration_path)
            match_result = extract_inlier_matches(left_path, right_path, matcher)
            if match_result is not None:
                save_match_visualization(
                    output_path=match_vis_output_path,
                    left_path=left_path,
                    right_path=right_path,
                    match_info=match_result,
                    max_matches_to_draw=args.match_vis_max,
                )
            if match_result is None or match_result["inlier_count"] < args.min_inliers:
                failure_count += 1
                save_pair_summary(
                    output_path=summary_output_path,
                    pair_name=pair_name,
                    status="failed",
                    image_variant=used_variant,
                    calibration_path=str(calibration_path),
                    message="not enough verified matches for calibration",
                    match_info=match_result,
                )
                print("  - Failed: not enough verified matches.")
                continue

            left_points = match_result["keypoints_left"]
            right_points = match_result["keypoints_right"]
            ones = np.ones((left_points.shape[0], 1), dtype=np.float64)
            u = np.concatenate((left_points, ones), axis=1).T
            ud = np.concatenate((right_points, ones), axis=1).T

            rotation_matrix, translation_vector = new_calibration(u, ud, k_left, k_right, baseline_m)

            save_rotation_matrix(r_output_path, rotation_matrix)
            save_translation_vector(t_output_path, translation_vector)
            save_pair_summary(
                output_path=summary_output_path,
                pair_name=pair_name,
                status="success",
                image_variant=used_variant,
                calibration_path=str(calibration_path),
                message="R and T estimated successfully",
                match_info=match_result,
            )
            success_count += 1
            print(f"  - Inliers: {match_result['inlier_count']}")
            print(f"  - Saved match visualization to: {match_vis_output_path}")
            print(f"  - Saved R to: {r_output_path}")
            print(f"  - Saved T to: {t_output_path}")
        except Exception as exc:
            failure_count += 1
            save_pair_summary(
                output_path=summary_output_path,
                pair_name=pair_name,
                status="failed",
                image_variant=used_variant,
                calibration_path=str(calibration_path),
                message=str(exc),
            )
            print(f"  - Failed: {exc}")

    print(f"\nFinished. Successful samples: {success_count}, failed samples: {failure_count}")
