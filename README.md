# Mastcam-Z Stereo Analysis Workflow

本项目提供了一套完整的 Mastcam-Z 双目相机图像处理、深度重建、沙纹测量以及风场参数反演的工具链。

## 核心工具说明

### STEP 1: 相机参数准备
- **[create_json.py](./create_json.py)**: 创建 Mastcam-Z 相机不同焦距参数的标准化 JSON 配置文件。
- **[create_k1_json.py](./create_k1_json.py)**: 基于论文中 110mm 焦距的理想模型，推断并创建包含 k1 畸变参数的 JSON 文件。

### STEP 2: 数据预处理与归类
- **[prepare_mastcam_pairs.py](./prepare_mastcam_pairs.py)**: 递归扫描输入目录，识别 Mastcam-Z 左右图对，并进行标准化重命名和初步校正。
  ```bash
  python prepare_mastcam_pairs.py --input_root './raw_data' --output_root './data' --overwrite --correction_mode none
  ```
  *注：该脚本会自动根据焦距码选择对应的 [mastcam_z_standard_json](./mastcam_z_standard_json/) 中的参数。*

### STEP 3: 相机自标定
- **[py_calibrator.py](./py_calibrator.py)**: **关键步骤**。利用对极几何约束进行相机外参（RT矩阵）的自标定。
  ```bash
  python py_calibrator.py --input_root ./data
  ```

### STEP 4: 立体深度计算
- **[batch_stereo_depth_force_row_error.py](./batch_stereo_depth_force_row_error.py)**: 批量进行立体校正（Rectification）和深度计算，生成视差图和深度图。
  ```bash
  python batch_stereo_depth_force_row_error.py --input_root ./data
  ```

### STEP 5: 交互式波长测量
- **[interactive_line_measure.py](./interactive_line_measure.py)**: 提供交互式界面，在校正后的图像上绘制沙波纹脊线，并根据 3D 信息计算其实际波长。
  ```bash
  python interactive_line_measure.py --input_root "./PrefectRusult" --resume
  ```

### STEP 6: 3D 数据导出
- **[export_lines_to_ply.py](./export_lines_to_ply.py)**: 将交互式测量的线段导出为 PLY 格式的 3D 点云文件，方便在 MeshLab 等软件中查看。
  ```bash
  python export_lines_to_ply.py --input_root "./PrefectRusult" --output_root "./PrefectRusult" --overwrite
  ```

### STEP 7: 风场过程指标计算
- **[compute_wind_process_metrics.py](./compute_wind_process_metrics.py)**: 计算详细的风场动力学指标，如摩阻速度（u*）、超阈值时长、输运强度等。
  ```bash
  python compute_wind_process_metrics.py "./aggregated_wind_data.csv" ./PrefectRusult --ustar_threshold 0.27
  ```

### STEP 8: 风速反向计算
- **[calculate_wavelength_from_wind.py](./calculate_wavelength_from_wind.py)**: 根据测量的沙纹参数和气象数据（[aggregated_wind_data.csv](./aggregated_wind_data.csv)），反演风场参数。
  ```bash
  python calculate_wavelength_from_wind.py "./aggregated_wind_data.csv" ./PrefectRusult --measured_mode endpoint --sclk_tolerance_sec 100000
  ```

---

## 结果展示 (Showcase)

以下展示了处理流程中生成的关键中间结果和最终测量图（示例数据来自 `PrefectRusult`）：

| 1. 校正后左图 (Rectified) | 2. 彩色视差图 (Disparity) |
| :---: | :---: |
| ![Rectified Left](PrefectRusult/0_0211_0685687588_456EBY_N0072050ZCAM08245_0340LMJ02/rt_rectified_left.png) | ![Disparity Color](PrefectRusult/0_0211_0685687588_456EBY_N0072050ZCAM08245_0340LMJ02/rt_disparity_map_color.png) |
| **3. 深度图 (Depth Map)** | **4. 交互式测量叠加 (Overlay)** |
| ![Depth Map](PrefectRusult/0_0211_0685687588_456EBY_N0072050ZCAM08245_0340LMJ02/rt_depth_map.png) | ![Measurement Overlay](PrefectRusult/0_0211_0685687588_456EBY_N0072050ZCAM08245_0340LMJ02/line_measurements_overlay_left.png) |

---

## 项目配置与数据说明

- **[mastcam_z_data.json](./mastcam_z_data.json)**: 包含左右相机的畸变参数配置。
- **[mastcam_z_standard_json/](./mastcam_z_standard_json/)**: 存放各焦距档位的标准相机内参。
- **[PrefectRusult/](./PrefectRusult/)**: 默认的算法输出根目录，包含视差、深度、校正图及测量结果。