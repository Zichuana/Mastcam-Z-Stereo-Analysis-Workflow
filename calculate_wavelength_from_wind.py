import pandas as pd
import numpy as np
import os
import argparse
import re
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. 物理常量与正向/反向公式 ---
# 必须与 calculate_wind_speed.py 保持一致
KAPPA = 0.4
Z0 = 0.001  # m

def calculate_u_star_from_u15(u_1_5):
    """
    根据 u_1.5 反推 u_star
    公式: u_1.5 = (u_star / KAPPA) * ln(1.5 / Z0)
    => u_star = u_1.5 * KAPPA / ln(1.5 / Z0)
    """
    if u_1_5 <= 0:
        return 0
    return u_1_5 * KAPPA / np.log(1.5 / Z0)

def calculate_wavelength_from_u_star(u_star):
    """
    根据 u_star 反推波长 (Linear Model)
    公式: u_star = 6.5 * lambda_m + 0.27
    => lambda_m = (u_star - 0.27) / 6.5
    """
    # 如果摩擦速度太小，可能算出来波长是负的，这在物理上意味着风速不够起沙
    if u_star <= 0.27:
        return 0 # 或者 None
    lambda_m = (u_star - 0.27) / 6.5
    return lambda_m * 1000.0 # 转换为 mm

# --- 2. 数据读取与处理 ---

def parse_sample_metadata(sample_name):
    """
    从样本目录名中解析 SOL 与 SCLK。
    支持如: 0307_0694204664_xxx / 0_0208_0685407292_xxx
    """
    tokens = sample_name.split("_")
    sol = None
    sclk = None

    for token in tokens:
        if sol is None and re.fullmatch(r"\d{4}", token):
            sol = int(token)
            continue
        if sclk is None and re.fullmatch(r"\d{9,11}", token):
            sclk = float(token)
        if sol is not None and sclk is not None:
            break

    return sol, sclk


def extract_sol_from_ltst(ltst_value):
    """
    LTST 示例: '0102 02:00:05'，返回 102。
    """
    text = str(ltst_value).strip()
    if not text:
        return None
    first = text.split(" ")[0]
    if re.fullmatch(r"\d{4}", first):
        return int(first)
    return None


def get_observed_target_wind(df_obs, sample_dir, sclk_tolerance_sec, wind_window_sec):
    """
    获取观测目标风速 (Mean + 2*Std)，按 SOL + SCLK 对齐。
    """
    sol, sclk = parse_sample_metadata(sample_dir)
    if sol is None or sclk is None:
        return None

    df_sol = df_obs[df_obs["SOL_NUM"] == sol]
    if df_sol.empty:
        return None

    closest_idx = (df_sol["SCLK_NUM"] - sclk).abs().idxmin()
    matched_sclk = float(df_sol.loc[closest_idx, "SCLK_NUM"])
    if abs(matched_sclk - sclk) > float(sclk_tolerance_sec):
        return None

    window_mask = (df_sol["SCLK_NUM"] - matched_sclk).abs() <= float(wind_window_sec)
    df_win = df_sol[window_mask]

    # 若存在状态列，优先使用稳定且车体静止的数据
    stable_cols = {"BOOM1_ALG_STATE_STABLE", "BOOM2_ALG_STATE_STABLE", "ROVER_STILL"}
    if stable_cols.issubset(df_win.columns):
        stable_mask = (
            (df_win["BOOM1_ALG_STATE_STABLE"] == 1)
            & (df_win["BOOM2_ALG_STATE_STABLE"] == 1)
            & (df_win["ROVER_STILL"] == 1)
        )
        if stable_mask.any():
            df_win = df_win[stable_mask]

    b1_data = pd.to_numeric(df_win["BOOM1_HORIZONTAL_WIND_SPEED"], errors="coerce")
    b2_data = pd.to_numeric(df_win["BOOM2_HORIZONTAL_WIND_SPEED"], errors="coerce")
    combined = pd.concat([b1_data, b2_data], ignore_index=True).dropna()

    if combined.empty:
        return None

    mean_val = combined.mean()
    std_val = combined.std()
    if pd.isna(std_val):
        std_val = 0.0

    return mean_val + 2 * std_val

def get_measured_wavelength(sample_dir_path, measured_mode="auto", shortest_percent=100.0):
    """
    读取 line_measurements.csv 中的实测波长 (mm)
    这里我们取所有波长的平均值作为该样本的代表波长
    """
    csv_path = os.path.join(sample_dir_path, "line_measurements.csv")
    if not os.path.exists(csv_path):
        return None

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None

    def read_col_mean(col_name):
        if col_name not in df.columns:
            return None
        values = pd.to_numeric(df[col_name], errors="coerce").dropna()
        if values.empty:
            return None
        values = values.sort_values().reset_index(drop=True)
        if shortest_percent < 100.0:
            keep_n = int(np.ceil(len(values) * shortest_percent / 100.0))
            keep_n = max(1, min(len(values), keep_n))
            values = values.iloc[:keep_n]
        return values.mean()

    if measured_mode == "endpoint":
        return read_col_mean("metric_endpoint_mm")

    if measured_mode == "arc":
        return read_col_mean("metric_arc_mm")

    # auto: 新格式优先端点毫米距离；若为空则回退到弧长毫米距离
    endpoint = read_col_mean("metric_endpoint_mm")
    if endpoint is not None:
        return endpoint

    arc = read_col_mean("metric_arc_mm")
    if arc is not None:
        return arc

    return None

# --- 3. 主逻辑 ---

def reverse_calculate_and_plot(
    csv_file,
    root_dir,
    output_dir,
    measured_mode,
    sclk_tolerance_sec,
    wind_window_sec,
    shortest_percent,
):
    print(f"读取观测数据: {csv_file}")
    print(f"实测波长列模式: {measured_mode}")
    print(f"SCLK容差: {sclk_tolerance_sec}s | 风速时间窗: +/-{wind_window_sec}s")
    print(f"实测波长最短保留比例: {shortest_percent}%")
    try:
        if csv_file.endswith('.csv'):
            df_obs = pd.read_csv(csv_file)
        else:
            df_obs = pd.read_excel(csv_file)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    if "SCLK" not in df_obs.columns or "LTST" not in df_obs.columns:
        print("缺少必要列: SCLK 或 LTST")
        return

    df_obs["SCLK_NUM"] = pd.to_numeric(df_obs["SCLK"], errors="coerce")
    df_obs["SOL_NUM"] = df_obs["LTST"].astype(str).apply(extract_sol_from_ltst)
    df_obs = df_obs.dropna(subset=["SCLK_NUM", "SOL_NUM"]).copy()
    df_obs["SOL_NUM"] = df_obs["SOL_NUM"].astype(int)
    if df_obs.empty:
        print("观测表中无可用的 SCLK/SOL 数据。")
        return
    
    sub_dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    
    results = []
    
    print(f"{'Sample':<35} | {'Obs Wind':<10} | {'Calc mm':<10} | {'Meas mm':<10} | {'Diff %':<10}")
    print("-" * 85)

    for sample_dir in sub_dirs:
        sample_path = os.path.join(root_dir, sample_dir)
        
        # 1. 获取观测风速目标 (Mean + 2*Std)
        obs_wind_target = get_observed_target_wind(
            df_obs=df_obs,
            sample_dir=sample_dir,
            sclk_tolerance_sec=sclk_tolerance_sec,
            wind_window_sec=wind_window_sec,
        )
        if obs_wind_target is None:
            continue
            
        # 2. 反推波长
        # Step 1: Wind Speed (1.5m) -> Friction Velocity (u*)
        u_star = calculate_u_star_from_u15(obs_wind_target)
        
        # Step 2: Friction Velocity -> Wavelength (mm)
        calc_wavelength_mm = calculate_wavelength_from_u_star(u_star)
        
        # 3. 获取实测波长
        meas_wavelength_mm = get_measured_wavelength(
            sample_path,
            measured_mode=measured_mode,
            shortest_percent=shortest_percent,
        )
        
        if meas_wavelength_mm is None or calc_wavelength_mm <= 0:
            continue
            
        # 4. 计算误差
        diff_percent = (abs(calc_wavelength_mm - meas_wavelength_mm) / meas_wavelength_mm) * 100
        
        print(f"{sample_dir:<35} | {obs_wind_target:<10.2f} | {calc_wavelength_mm:<10.2f} | {meas_wavelength_mm:<10.2f} | {diff_percent:<10.1f}")
        
        results.append({
            'sample': sample_dir,
            'obs_wind': obs_wind_target,
            'calc_mm': calc_wavelength_mm,
            'meas_mm': meas_wavelength_mm,
            'diff_percent': diff_percent
        })

    if not results:
        print("没有有效数据进行绘图。")
        return

    df_res = pd.DataFrame(results)
    
    # 保存CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "wavelength_reverse_calculation.csv")
    df_res.to_csv(csv_path, index=False)
    print(f"\n反推结果已保存至: {csv_path}")
    
    # --- 绘图 ---
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False 
    
    plt.figure(figsize=(10, 10))
    
    # 绘制对角线 y=x
    max_val = max(df_res['calc_mm'].max(), df_res['meas_mm'].max()) * 1.1
    plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='理想匹配 (y=x)')
    
    # 绘制散点
    # 根据误差着色
    scatter = plt.scatter(df_res['meas_mm'], df_res['calc_mm'], 
                          c=df_res['diff_percent'], cmap='viridis_r', 
                          s=100, edgecolors='k', alpha=0.8)
    
    plt.colorbar(scatter, label='相对误差 (%)')
    
    plt.xlabel('实测波长 (mm)', fontsize=14)
    plt.ylabel('反推理论波长 (mm) [基于 Mean+2σ 风速]', fontsize=14)
    plt.title('实测波长 vs 基于观测风速反推的理论波长', fontsize=16, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.axis('equal')
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    
    plot_path = os.path.join(output_dir, "wavelength_comparison_scatter.png")
    plt.savefig(plot_path, dpi=300)
    print(f"对比图已保存至: {plot_path}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="根据观测风速反推波长并与实测波长对比")
    parser.add_argument("csv_file", type=str, help="观测风速CSV文件")
    parser.add_argument("root_dir", type=str, help="样本根目录")
    parser.add_argument("--out_dir", type=str, default="visualizations_reverse", help="输出目录")
    parser.add_argument(
        "--measured_mode",
        type=str,
        default="auto",
        choices=["auto", "endpoint", "arc"],
        help="实测波长读取模式：auto(优先endpoint再arc)、endpoint(仅端点)、arc(仅弧长)。",
    )
    parser.add_argument(
        "--sclk_tolerance_sec",
        type=float,
        default=60.0,
        help="样本SCLK与风数据最近邻匹配允许的最大时间差（秒）。",
    )
    parser.add_argument(
        "--wind_window_sec",
        type=float,
        default=30.0,
        help="围绕匹配SCLK的风速统计时间窗半宽（秒），即使用 +/-window 的数据。",
    )
    parser.add_argument(
        "--shortest_percent",
        type=float,
        default=100.0,
        help="每个样本仅保留最短前X%%的线段波长再求均值（1-100）。",
    )
    
    args = parser.parse_args()
    if not (1.0 <= args.shortest_percent <= 100.0):
        raise ValueError("--shortest_percent must be within [1, 100].")
    
    reverse_calculate_and_plot(
        args.csv_file,
        args.root_dir,
        args.out_dir,
        args.measured_mode,
        args.sclk_tolerance_sec,
        args.wind_window_sec,
        args.shortest_percent,
    )
