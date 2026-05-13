
import numpy as np
import json

def generate_config():
    # --- 1. 锚定基准 (Anchor) ---
    # 左右相机在 110mm 处数据一致：f_precise = 109.9, HFOV = 6.18
    # 我们以此作为 k1 = 0 的物理基准
    ref_f = 109.9
    ref_hfov = 6.18
    # 计算传感器等效常数 (尺子)
    ref_constant = ref_f * np.tan(np.radians(ref_hfov / 2.0))

    def solve_k1(f_p, hfov):
        r_measured = np.tan(np.radians(hfov / 2.0))
        r_ideal = ref_constant / f_p
        # 反解 k1: r_measured = r_ideal * (1 + k1 * r_ideal^2)
        # 变形得: k1 = (r_measured / r_ideal - 1) / (r_ideal^2)
        k1 = (r_measured / r_ideal - 1) / (r_ideal**2)
        return float(round(k1, 6))

    # --- 2. Hayes 2021 Table 10 修正数据 ---
    # 格式: (理论焦距 f_theory, 精确焦距 f_precise, 实测 HFOV)
    data_left = [
        (26, 26.16, 25.6), (34, 34.49, 19.6), (48, 49.22, 13.8), 
        (63, 63.67, 10.7), (79, 79.65, 8.56), (100, 100.1, 6.79), (110, 109.9, 6.18)
    ]

    data_right = [
        (26, 26.16, 25.6), (34, 34.52, 19.6), (48, 49.26, 13.8), 
        (63, 63.69, 10.7), (79, 79.65, 8.56), (100, 100.0, 6.79), (110, 109.9, 6.18)
    ]


    # --- 3. 构造字典结构 ---
    final_config = {"left_camera": {}, "right_camera": {}}

    for f_t, f_p, hf in data_left:
        final_config["left_camera"][str(f_t)] = {
            "f_precise": f_p,
            "k1": solve_k1(f_p, hf),
            "k2": 0.0
        }

    for f_t, f_p, hf in data_right:
        final_config["right_camera"][str(f_t)] = {
            "f_precise": f_p,
            "k1": solve_k1(f_p, hf),
            "k2": 0.0
        }

    # --- 4. 写入文件 ---
    with open("mastcam_z_data.json", "w") as f:
        json.dump(final_config, f, indent=4)

if __name__ == "__main__":
    generate_config()
    print("✅ 脚本运行成功，mastcam_z_data.json 已生成。")