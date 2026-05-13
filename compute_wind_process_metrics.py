import argparse
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Keep consistent with the existing wind-speed/wavelength scripts.
KAPPA = 0.4
Z0 = 0.001  # m


def calculate_u_star_from_u15(u_1_5: np.ndarray) -> np.ndarray:
    """Convert horizontal wind speed at 1.5 m to friction velocity u*."""
    denom = np.log(1.5 / Z0)
    return (u_1_5 * KAPPA) / denom


def parse_sample_metadata(sample_name: str) -> Tuple[Optional[int], Optional[float]]:
    """
    Parse SOL and SCLK from sample folder names.
    Supports names like:
    - 0307_0694204664_...
    - 0_0208_0685407292_...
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


def extract_sol_from_ltst(ltst_value: str) -> Optional[int]:
    """
    LTST examples:
    - '0102 02:00:05' -> 102
    """
    text = str(ltst_value).strip()
    if not text:
        return None
    first = text.split(" ")[0]
    if re.fullmatch(r"\d{4}", first):
        return int(first)
    return None


def load_measured_wavelength(
    sample_dir: Path,
    measured_mode: str,
    shortest_percent: float,
) -> Optional[float]:
    """Read measured wavelength (mm) from line_measurements.csv."""
    csv_path = sample_dir / "line_measurements.csv"
    if not csv_path.exists():
        return None

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None

    def read_col_mean(col_name: str) -> Optional[float]:
        if col_name not in df.columns:
            return None
        vals = pd.to_numeric(df[col_name], errors="coerce").dropna()
        if vals.empty:
            return None
        vals = vals.sort_values().reset_index(drop=True)
        if shortest_percent < 100.0:
            keep_n = int(np.ceil(len(vals) * shortest_percent / 100.0))
            keep_n = max(1, min(len(vals), keep_n))
            vals = vals.iloc[:keep_n]
        return float(vals.mean())

    if measured_mode == "endpoint":
        return read_col_mean("metric_endpoint_mm")
    if measured_mode == "arc":
        return read_col_mean("metric_arc_mm")

    # auto
    endpoint = read_col_mean("metric_endpoint_mm")
    if endpoint is not None:
        return endpoint
    return read_col_mean("metric_arc_mm")


def preprocess_wind_dataframe(df_wind: pd.DataFrame) -> pd.DataFrame:
    """Build SOL_NUM and numeric SCLK columns and drop unusable rows."""
    if "SCLK" not in df_wind.columns or "LTST" not in df_wind.columns:
        raise KeyError("Wind file must contain SCLK and LTST columns.")

    out = df_wind.copy()
    out["SCLK_NUM"] = pd.to_numeric(out["SCLK"], errors="coerce")
    out["SOL_NUM"] = out["LTST"].astype(str).apply(extract_sol_from_ltst)
    out = out.dropna(subset=["SCLK_NUM", "SOL_NUM"]).copy()
    out["SOL_NUM"] = out["SOL_NUM"].astype(int)

    for col in ["BOOM1_HORIZONTAL_WIND_SPEED", "BOOM2_HORIZONTAL_WIND_SPEED"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def sample_interval_seconds(df_window: pd.DataFrame) -> float:
    """Estimate sampling interval from SCLK values."""
    if len(df_window) < 2:
        return 1.0
    diffs = np.diff(np.sort(df_window["SCLK_NUM"].values.astype(np.float64)))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return 1.0
    return float(np.median(diffs))


def count_exceedance_events(flag_array: np.ndarray) -> int:
    """Count number of continuous True segments."""
    if flag_array.size == 0:
        return 0
    starts = np.logical_and(flag_array, np.logical_not(np.r_[False, flag_array[:-1]]))
    return int(np.count_nonzero(starts))


def build_u15_series(df_window: pd.DataFrame) -> np.ndarray:
    """
    Build one representative u_1.5 series per timestamp.
    Uses mean of available boom1/boom2 horizontal wind speed for each row.
    """
    b1 = df_window["BOOM1_HORIZONTAL_WIND_SPEED"].values.astype(np.float64)
    b2 = df_window["BOOM2_HORIZONTAL_WIND_SPEED"].values.astype(np.float64)
    stacked = np.vstack([b1, b2]).T  # shape [N, 2]
    u15 = np.nanmean(stacked, axis=1)
    return u15


def maybe_filter_stable_rows(df_window: pd.DataFrame, use_stable_only: bool) -> pd.DataFrame:
    if not use_stable_only:
        return df_window

    required = {"BOOM1_ALG_STATE_STABLE", "BOOM2_ALG_STATE_STABLE", "ROVER_STILL"}
    if not required.issubset(df_window.columns):
        return df_window

    mask = (
        (pd.to_numeric(df_window["BOOM1_ALG_STATE_STABLE"], errors="coerce") == 1)
        & (pd.to_numeric(df_window["BOOM2_ALG_STATE_STABLE"], errors="coerce") == 1)
        & (pd.to_numeric(df_window["ROVER_STILL"], errors="coerce") == 1)
    )
    filtered = df_window[mask]
    return filtered if not filtered.empty else df_window


def compute_metrics_for_sample(
    df_wind: pd.DataFrame,
    sample_name: str,
    sclk_tolerance_sec: float,
    wind_window_sec: float,
    ustar_threshold: float,
    use_stable_only: bool,
) -> Optional[Dict[str, float]]:
    sol, sclk = parse_sample_metadata(sample_name)
    if sol is None or sclk is None:
        return None

    df_sol = df_wind[df_wind["SOL_NUM"] == sol]
    if df_sol.empty:
        return None

    idx = (df_sol["SCLK_NUM"] - sclk).abs().idxmin()
    matched_sclk = float(df_sol.loc[idx, "SCLK_NUM"])
    sclk_delta = abs(matched_sclk - sclk)
    if sclk_delta > sclk_tolerance_sec:
        return None

    mask = (df_sol["SCLK_NUM"] - matched_sclk).abs() <= wind_window_sec
    df_window = df_sol[mask].copy()
    if df_window.empty:
        return None

    df_window = maybe_filter_stable_rows(df_window, use_stable_only=use_stable_only)
    if df_window.empty:
        return None

    u15 = build_u15_series(df_window)
    valid = np.isfinite(u15) & (u15 > 0)
    u15 = u15[valid]
    if u15.size == 0:
        return None

    ustar = calculate_u_star_from_u15(u15)
    dt = sample_interval_seconds(df_window)

    exceed = ustar > ustar_threshold
    exceed_ratio = float(np.mean(exceed))
    exceed_duration_sec = float(np.count_nonzero(exceed) * dt)
    transport_intensity = float(np.sum(np.maximum(ustar - ustar_threshold, 0.0)) * dt)
    exceed_events = count_exceedance_events(exceed)

    return {
        "sol": sol,
        "sample_sclk": float(sclk),
        "matched_sclk": matched_sclk,
        "sclk_delta_sec": float(sclk_delta),
        "window_half_width_sec": float(wind_window_sec),
        "window_row_count": int(len(df_window)),
        "estimated_dt_sec": float(dt),
        "u15_mean_mps": float(np.mean(u15)),
        "u15_std_mps": float(np.std(u15)),
        "u15_p90_mps": float(np.percentile(u15, 90)),
        "u15_p95_mps": float(np.percentile(u15, 95)),
        "u15_max_mps": float(np.max(u15)),
        "ustar_mean": float(np.mean(ustar)),
        "ustar_std": float(np.std(ustar)),
        "ustar_p90": float(np.percentile(ustar, 90)),
        "ustar_p95": float(np.percentile(ustar, 95)),
        "ustar_max": float(np.max(ustar)),
        "ustar_threshold": float(ustar_threshold),
        "exceed_ratio": exceed_ratio,
        "exceed_duration_sec": exceed_duration_sec,
        "exceed_events": int(exceed_events),
        "transport_intensity": transport_intensity,
    }


def collect_sample_dirs(root_dir: Path) -> List[Path]:
    if not root_dir.exists():
        raise FileNotFoundError(f"Root path does not exist: {root_dir}")

    direct_csv = root_dir / "line_measurements.csv"
    if direct_csv.exists():
        return [root_dir]

    out = []
    for child in sorted(root_dir.iterdir()):
        if child.is_dir() and (child / "line_measurements.csv").exists():
            out.append(child)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-sample wind-process metrics aligned by SOL+SCLK."
    )
    parser.add_argument("wind_file", type=str, help="aggregated_wind_data CSV/Excel path")
    parser.add_argument("root_dir", type=str, help="sample root dir or single sample dir")
    parser.add_argument(
        "--out_csv",
        type=str,
        default="wind_process_metrics.csv",
        help="Output CSV path for per-sample metrics",
    )
    parser.add_argument(
        "--measured_mode",
        type=str,
        default="auto",
        choices=["auto", "endpoint", "arc"],
        help="Measured wavelength source column selection.",
    )
    parser.add_argument(
        "--sclk_tolerance_sec",
        type=float,
        default=60.0,
        help="Maximum allowed SCLK delta between sample and nearest wind record.",
    )
    parser.add_argument(
        "--wind_window_sec",
        type=float,
        default=30.0,
        help="Half-width (seconds) of the wind window around matched SCLK.",
    )
    parser.add_argument(
        "--ustar_threshold",
        type=float,
        default=0.27,
        help="u* threshold for exceedance metrics.",
    )
    parser.add_argument(
        "--stable_only",
        action="store_true",
        help="Prefer stable & rover-still rows when status columns exist.",
    )
    parser.add_argument(
        "--shortest_percent",
        type=float,
        default=100.0,
        help="For each sample, keep only the shortest X%% measured lines before averaging (1-100).",
    )
    args = parser.parse_args()

    if not (1.0 <= args.shortest_percent <= 100.0):
        raise ValueError("--shortest_percent must be within [1, 100].")

    wind_path = Path(args.wind_file).resolve()
    root_dir = Path(args.root_dir).resolve()
    out_csv = Path(args.out_csv).resolve()

    if not wind_path.exists():
        raise FileNotFoundError(f"Wind file does not exist: {wind_path}")

    if str(wind_path).lower().endswith(".csv"):
        df_wind_raw = pd.read_csv(wind_path)
    else:
        df_wind_raw = pd.read_excel(wind_path)

    df_wind = preprocess_wind_dataframe(df_wind_raw)
    sample_dirs = collect_sample_dirs(root_dir)
    if not sample_dirs:
        print("No sample directories with line_measurements.csv found.")
        return

    print(f"Wind rows usable: {len(df_wind)}")
    print(f"Samples found: {len(sample_dirs)}")
    print(f"Measured shortest percent kept: {args.shortest_percent}%")
    print(
        "Params | "
        f"mode={args.measured_mode}, "
        f"sclk_tolerance_sec={args.sclk_tolerance_sec}, "
        f"wind_window_sec={args.wind_window_sec}, "
        f"ustar_threshold={args.ustar_threshold}, "
        f"stable_only={args.stable_only}"
    )

    rows = []
    skip_measured = 0
    skip_match = 0
    for sample_dir in sample_dirs:
        sample_name = sample_dir.name
        sol, sclk = parse_sample_metadata(sample_name)
        print(f"\n[Sample] {sample_name}")
        print(f"  parsed_sol={sol}, parsed_sclk={sclk}")

        meas_mm = load_measured_wavelength(
            sample_dir,
            measured_mode=args.measured_mode,
            shortest_percent=args.shortest_percent,
        )
        if meas_mm is None:
            print(f"Skip {sample_name}: measured wavelength missing ({args.measured_mode})")
            skip_measured += 1
            continue
        print(f"  measured_wavelength_mm={meas_mm:.3f}")

        metrics = compute_metrics_for_sample(
            df_wind=df_wind,
            sample_name=sample_name,
            sclk_tolerance_sec=args.sclk_tolerance_sec,
            wind_window_sec=args.wind_window_sec,
            ustar_threshold=args.ustar_threshold,
            use_stable_only=args.stable_only,
        )
        if metrics is None:
            print(f"Skip {sample_name}: no valid SOL+SCLK wind match.")
            skip_match += 1
            continue

        print(
            "  match | "
            f"matched_sclk={metrics['matched_sclk']:.1f}, "
            f"delta={metrics['sclk_delta_sec']:.1f}s, "
            f"rows={metrics['window_row_count']}, "
            f"u15_mean={metrics['u15_mean_mps']:.3f}, "
            f"ustar_mean={metrics['ustar_mean']:.3f}"
        )

        metrics["sample"] = sample_name
        metrics["measured_mode"] = args.measured_mode
        metrics["measured_wavelength_mm"] = float(meas_mm)
        rows.append(metrics)

    if not rows:
        print("No valid merged samples. Nothing to save.")
        return

    df_out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)

    print(f"Saved metrics: {out_csv}")
    print(f"Rows: {len(df_out)}")
    print(
        "Summary | "
        f"total={len(sample_dirs)}, "
        f"saved={len(rows)}, "
        f"skip_measured={skip_measured}, "
        f"skip_match={skip_match}"
    )


if __name__ == "__main__":
    main()
