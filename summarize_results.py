"""聚合 experiment/results/ 下全部 results_*.csv → 跨方法对比总表。

输出:
- experiment/results/summary_all_methods.csv : 逐档 × 方法的 mean/median/RMSE
- stdout : 对齐打印（mean 与 median），标注各档最优方法

用法: python summarize_results.py
"""
from __future__ import annotations

import paths

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = paths.RESULTS_DIR
TIMES = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]

# 方法名 → 显示名（顺序即表顺序）
METHODS = [
    ("results_10seeds.csv", "C25-Spc"),
    ("results_gen_10seeds.csv", "C25-Gen"),
    ("results_orbitnet_10seeds.csv", "OrbitNet"),
    ("results_itransformer_10seeds.csv", "iTransformer"),
    ("results_node_10seeds.csv", "NODE"),
    ("results_elift_10seeds.csv", "E-Lift"),
]


def main() -> None:
    frames = []
    for fname, disp in METHODS:
        p = RESULTS / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        agg = (df.groupby("t")[["baseline_mean_km", "model_mean_km",
                                "model_median_km", "model_rmse_km"]]
               .mean().round(2))
        agg.columns = ["sgdp4_mean", "mean", "median", "rmse"]
        agg.insert(0, "method", disp)
        frames.append(agg.reset_index())
        n_seeds = df["seed"].nunique()
        print(f"# {disp}: {n_seeds} seeds, {len(df)} rows")
    if not frames:
        print("无结果文件")
        return
    long = pd.concat(frames, ignore_index=True)
    long.to_csv(RESULTS / "summary_all_methods.csv", index=False)

    # 透视: 行=档位, 列=方法
    pv_mean = long.pivot(index="t", columns="method", values="mean").reindex(TIMES)
    pv_med = long.pivot(index="t", columns="method", values="median").reindex(TIMES)
    sgd = long.groupby("t")["sgdp4_mean"].first().reindex(TIMES)

    print("\n=== 平均空间误差 (km, 10 seeds 均值) ===")
    print(f"{'H(h)':>6} {'SGDP4':>9}", end="")
    cols = [d for _, d in METHODS if d in pv_mean.columns]
    for c in cols:
        print(f" {c:>12}", end="")
    print()
    for t in TIMES:
        best = pv_mean.loc[t, cols].idxmin()
        row = f"{t:>6} {sgd[t]:>9.2f}"
        for c in cols:
            v = pv_mean.loc[t, c]
            mark = "*" if c == best else " "
            row += f" {v:>11.2f}{mark}"
        print(row + f"   (best={best})")

    print("\n=== 中位空间误差 (km) ===")
    print(f"{'H(h)':>6} {'SGDP4':>9}", end="")
    for c in cols:
        print(f" {c:>12}", end="")
    print()
    for t in TIMES:
        best = pv_med.loc[t, cols].idxmin()
        row = f"{t:>6} {'—':>9}"
        for c in cols:
            v = pv_med.loc[t, c]
            mark = "*" if c == best else " "
            row += f" {v:>11.2f}{mark}"
        print(row + f"   (best={best})")
    print("\n(* = 该档最优; CSV: experiment/results/summary_all_methods.csv)")


if __name__ == "__main__":
    main()
