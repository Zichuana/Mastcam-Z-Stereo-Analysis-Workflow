import json
import os

# 基础传感器参数
pixel_size_mm = 0.0074 
img_width = 1648
img_height = 1200

# 1. 固定主点：直接指向图像中心 (1600/2, 1200/2)
cx_fixed = round(img_width / 2.0, 6)
cy_fixed = round(img_height / 2.0, 6)

# 2. 从表格提取的数据
nominal_focals = ["26", "34", "48", "63", "79", "100", "110"]
# Focal Length Left (FL_l)
fl_left_list = [26.16, 34.49, 49.22, 63.67, 79.65, 100.1, 109.9]
# Focal Length Right (FL_l) - 表格中右侧也标为 FL_l，实为 Right
fl_right_list = [26.16, 34.52, 49.26, 63.69, 79.65, 100.0, 109.9]
# Stereo Baseline [mm]
baselines = [242.9, 243.2, 244.0, 244.1, 244.3, 244.2, 243.4]

# 创建保存文件夹
output_dir = "mastcam_z_standard_json"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for i in range(len(nominal_focals)):
    # 计算 fx, fy (左右图分别计算)
    # 计算公式：f_pixel = f_mm / 0.0074
    fx_left = round(fl_left_list[i] / pixel_size_mm, 6)
    fy_left = fx_left
    fx_right = round(fl_right_list[i] / pixel_size_mm, 6)
    fy_right = fx_right
    
    # 构造标准双目参数 JSON
    calib_data = {
        "focal_length_nominal": nominal_focals[i],
        "focal_left": round(fl_left_list[i], 6),
        "focal_right": round(fl_right_list[i], 6),
        "fx_left": fx_left,
        "fy_left": fy_left,
        "fx_right": fx_right,
        "fy_right": fy_right,
        "cx": cx_fixed,
        "cy": cy_fixed,
        "baseline_mm": round(baselines[i], 6),
        "unit": "pixel (for f and c), mm (for baseline)"
    }
    
    file_name = f"{nominal_focals[i]}.json"
    with open(os.path.join(output_dir, file_name), 'w') as f:
        json.dump(calib_data, f, indent=6)

print(f"成功！已生成 7 个标准校准文件，cx/cy 统一固定为 {cx_fixed}/{cy_fixed}。")