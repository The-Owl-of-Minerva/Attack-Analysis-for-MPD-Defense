# -*- coding: utf-8 -*-
#升级版本，这个支持.npy版本

"""
compare_mpd_surrogate_overlap_v2.py

支持三种输入：
1. --membrane_npy: 推荐。读取 all_centered_membrane_values_sampled.npy，即 V - Vth 原始样本
2. --membrane_csv: 读取包含 V_minus_Vth / centered / x 等列的 csv
3. --summary_csv: 只有 summary 表时，用 mean/std 近似生成样本

例子：
python compare_mpd_surrogate_overlap_v2.py --membrane_npy ./figures/membrane_exp10/all_centered_membrane_values_sampled.npy --save_dir ./figures/overlap_compare

输出：
- overlap_all_surrogates.png
- overlap_scores.csv
- overlap_scores_bar.png
- surrogate_curves.png
- mpd_sample_summary.csv
- mpd_density_and_surrogate_curves.csv
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPS = 1e-12


# =========================
# Surrogate definitions
# =========================

def normalize_peak(y):
    y = np.asarray(y, dtype=np.float64)
    m = np.nanmax(np.abs(y))
    if m < EPS:
        return y
    return y / m


def sg_atan(x, alpha=2.0):
    return alpha / (2.0 * (1.0 + (math.pi * alpha * x / 2.0) ** 2))


def sg_sigmoid(x, alpha=4.0):
    z = np.clip(alpha * x, -60, 60)
    s = 1.0 / (1.0 + np.exp(-z))
    return alpha * s * (1.0 - s)


def sg_rect(x, width=1.0):
    return (np.abs(x) <= width / 2.0).astype(np.float64)


def sg_triangular(x, width=2.0):
    y = 1.0 - np.abs(x) / (width / 2.0)
    return np.maximum(y, 0.0)


def sg_gaussian(x, sigma=0.5):
    return np.exp(-(x ** 2) / (2.0 * sigma ** 2))


def sg_qgate_like(x, alpha=2.0):
    # 先用 QGate-like 形状；后面可以按 my_node.py 的精确公式替换
    return 1.0 / (1.0 + (alpha * x) ** 4)


def sg_assg_like_wider(x, alpha=2.0, beta=0.5):
    # 用更宽的 atan 近似 ASSG 的 adaptive/wider 梯度覆盖
    alpha_eff = max(alpha * beta, EPS)
    return sg_atan(x, alpha=alpha_eff)


def sg_assg_like_sharper(x, alpha=2.0, beta=2.0):
    # 更尖的 atan 参考版本，方便比较
    alpha_eff = max(alpha * beta, EPS)
    return sg_atan(x, alpha=alpha_eff)


def build_surrogates(x_grid):
    curves = {
        "Atan_alpha2": sg_atan(x_grid, alpha=2.0),
        "Sigmoid_alpha4": sg_sigmoid(x_grid, alpha=4.0),
        "Rect_width1": sg_rect(x_grid, width=1.0),
        "Rect_width2": sg_rect(x_grid, width=2.0),
        "Triangular_width2": sg_triangular(x_grid, width=2.0),
        "Gaussian_sigma0.5": sg_gaussian(x_grid, sigma=0.5),
        "Gaussian_sigma1.0": sg_gaussian(x_grid, sigma=1.0),
        "QGate_like": sg_qgate_like(x_grid, alpha=2.0),
        "ASSG_like_wider": sg_assg_like_wider(x_grid, alpha=2.0, beta=0.5),
        "ASSG_like_sharper": sg_assg_like_sharper(x_grid, alpha=2.0, beta=2.0),
    }
    return {k: normalize_peak(v) for k, v in curves.items()}


# =========================
# Loading data
# =========================

def load_npy(path):
    arr = np.load(path, allow_pickle=False)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    return arr


def find_centered_column(df):
    candidates = [
        "V_minus_Vth", "v_minus_vth", "centered", "centered_v",
        "mem_minus_vth", "V-Vth", "V_minus_threshold", "x"
    ]
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]

    for c in df.columns:
        cl = c.lower()
        if ("minus" in cl and ("vth" in cl or "threshold" in cl)) or ("center" in cl):
            return c

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) == 1:
        return numeric_cols[0]

    raise ValueError("找不到 V - Vth 列。请检查 csv 列名。")


def load_csv(path):
    df = pd.read_csv(path)
    col = find_centered_column(df)
    arr = df[col].to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return arr


def load_summary_approx(path, n_per_layer=20000):
    df = pd.read_csv(path)
    cols_lower = {c.lower(): c for c in df.columns}

    def pick(possible):
        for p in possible:
            if p.lower() in cols_lower:
                return cols_lower[p.lower()]
        for c in df.columns:
            cl = c.lower()
            if any(p.lower() in cl for p in possible):
                return c
        return None

    mean_col = pick(["centered_mean", "mean_v_minus_vth", "v_minus_vth_mean", "mean"])
    std_col = pick(["centered_std", "std_v_minus_vth", "v_minus_vth_std", "std"])

    if mean_col is None or std_col is None:
        raise ValueError("summary_csv 中找不到 centered_mean / centered_std，建议改用 npy。")

    rng = np.random.default_rng(2026)
    samples = []

    for _, row in df.iterrows():
        mu = float(row[mean_col])
        sd = float(row[std_col])
        if np.isfinite(mu) and np.isfinite(sd) and sd > 0:
            samples.append(rng.normal(mu, sd, size=n_per_layer))

    if not samples:
        raise ValueError("summary_csv 中没有可用行。")
    return np.concatenate(samples)


# =========================
# MPD + overlap
# =========================

def histogram_density(samples, x_grid):
    dx = x_grid[1] - x_grid[0]
    edges = np.concatenate([
        [x_grid[0] - dx / 2.0],
        (x_grid[:-1] + x_grid[1:]) / 2.0,
        [x_grid[-1] + dx / 2.0],
    ])
    hist, _ = np.histogram(samples, bins=edges, density=True)
    return hist.astype(np.float64)


def compute_overlap(x_grid, density, sg):
    dx = x_grid[1] - x_grid[0]
    return float(np.sum(density * sg) * dx)


def summarize_samples(samples):
    return {
        "n": int(samples.size),
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples)),
        "min": float(np.min(samples)),
        "p01": float(np.percentile(samples, 1)),
        "p05": float(np.percentile(samples, 5)),
        "p25": float(np.percentile(samples, 25)),
        "median": float(np.percentile(samples, 50)),
        "p75": float(np.percentile(samples, 75)),
        "p95": float(np.percentile(samples, 95)),
        "p99": float(np.percentile(samples, 99)),
        "max": float(np.max(samples)),
        "near_0_abs_0.5_ratio": float(np.mean(np.abs(samples) <= 0.5)),
        "near_0_abs_1.0_ratio": float(np.mean(np.abs(samples) <= 1.0)),
        "below_threshold_ratio": float(np.mean(samples < 0.0)),
        "above_threshold_ratio": float(np.mean(samples >= 0.0)),
    }


# =========================
# Plot
# =========================

def plot_surrogate_curves(x_grid, curves, save_path):
    plt.figure(figsize=(12, 7))
    for name, y in curves.items():
        plt.plot(x_grid, y, label=name, linewidth=2)
    plt.axvline(0, linestyle="--", linewidth=1.5, label="Threshold center")
    plt.xlabel("V - Vth")
    plt.ylabel("Peak-normalized surrogate gradient")
    plt.title("Surrogate gradient curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_overlap_all(x_grid, density, curves, scores, save_path):
    plt.figure(figsize=(13, 8))
    plt.plot(x_grid, density, linewidth=2.5, label="MPD density: V - Vth")

    top_names = scores.sort_values("overlap", ascending=False)["surrogate"].head(7).tolist()
    scale = max(np.max(density), EPS)
    for name in top_names:
        plt.plot(x_grid, curves[name] * scale, linewidth=2.0, label=f"{name} (scaled)")

    plt.axvline(0, linestyle="--", linewidth=1.5, label="Threshold center")
    plt.xlabel("V - Vth")
    plt.ylabel("Density / scaled surrogate")
    plt.title("MPD vs surrogate gradients: overlap comparison")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_bar_scores(scores, save_path):
    s = scores.sort_values("overlap", ascending=False)
    plt.figure(figsize=(12, 6))
    plt.bar(s["surrogate"], s["overlap"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Overlap score")
    plt.title("Overlap score by surrogate")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--membrane_npy", type=str, default=None,
                        help="推荐：all_centered_membrane_values_sampled.npy，即 V - Vth 样本")
    parser.add_argument("--membrane_csv", type=str, default=None,
                        help="包含 V_minus_Vth / centered / x 列的 csv")
    parser.add_argument("--summary_csv", type=str, default=None,
                        help="只有 summary 表时使用，不如 npy 精准")
    parser.add_argument("--save_dir", type=str, default="./figures/overlap_compare")
    parser.add_argument("--x_min", type=float, default=None)
    parser.add_argument("--x_max", type=float, default=None)
    parser.add_argument("--num_grid", type=int, default=2000)
    parser.add_argument("--clip_percentile", type=float, default=0.5)
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.membrane_npy:
        samples = load_npy(Path(args.membrane_npy))
        source = args.membrane_npy
        source_type = "raw_npy"
    elif args.membrane_csv:
        samples = load_csv(Path(args.membrane_csv))
        source = args.membrane_csv
        source_type = "raw_csv"
    elif args.summary_csv:
        samples = load_summary_approx(Path(args.summary_csv))
        source = args.summary_csv
        source_type = "summary_approximation"
    else:
        raise ValueError("请提供 --membrane_npy、--membrane_csv 或 --summary_csv 之一。")

    if samples.size < 100:
        raise ValueError(f"样本太少：{samples.size}")

    original_summary = summarize_samples(samples)

    # 裁掉极端 outlier，让主图更稳定
    if args.clip_percentile and args.clip_percentile > 0:
        lo = np.percentile(samples, args.clip_percentile)
        hi = np.percentile(samples, 100 - args.clip_percentile)
        samples_used = samples[(samples >= lo) & (samples <= hi)]
    else:
        samples_used = samples

    x_min = args.x_min if args.x_min is not None else float(np.percentile(samples_used, 0.2))
    x_max = args.x_max if args.x_max is not None else float(np.percentile(samples_used, 99.8))

    # 强制覆盖 threshold 附近，便于画 surrogate
    x_min = min(x_min, -3.0)
    x_max = max(x_max, 3.0)

    x_grid = np.linspace(x_min, x_max, args.num_grid)
    density = histogram_density(samples_used, x_grid)
    curves = build_surrogates(x_grid)

    rows = []
    for name, curve in curves.items():
        rows.append({
            "surrogate": name,
            "overlap": compute_overlap(x_grid, density, curve),
            "peak_normalized": True,
            "x_min": x_min,
            "x_max": x_max,
            "source_type": source_type,
            "source": source,
            "used_n": int(samples_used.size),
        })

    scores = pd.DataFrame(rows).sort_values("overlap", ascending=False)
    scores.to_csv(save_dir / "overlap_scores.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([original_summary]).to_csv(save_dir / "mpd_sample_summary.csv", index=False, encoding="utf-8-sig")

    density_df = pd.DataFrame({"x": x_grid, "mpd_density": density})
    for name, curve in curves.items():
        density_df[name] = curve
    density_df.to_csv(save_dir / "mpd_density_and_surrogate_curves.csv", index=False, encoding="utf-8-sig")

    plot_surrogate_curves(x_grid, curves, save_dir / "surrogate_curves.png")
    plot_overlap_all(x_grid, density, curves, scores, save_dir / "overlap_all_surrogates.png")
    plot_bar_scores(scores, save_dir / "overlap_scores_bar.png")

    print("\nDone.")
    print(f"Source type: {source_type}")
    print(f"Source: {source}")
    print(f"Save dir: {save_dir}")

    print("\nMPD sample summary:")
    for k, v in original_summary.items():
        print(f"  {k}: {v}")

    print("\nOverlap ranking:")
    print(scores[["surrogate", "overlap"]].to_string(index=False))

    print("\nGenerated files:")
    for name in [
        "overlap_scores.csv",
        "mpd_sample_summary.csv",
        "mpd_density_and_surrogate_curves.csv",
        "surrogate_curves.png",
        "overlap_all_surrogates.png",
        "overlap_scores_bar.png",
    ]:
        print(f"  {save_dir / name}")


if __name__ == "__main__":
    main()
