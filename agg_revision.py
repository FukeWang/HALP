"""汇总第一轮修改补充实验：β∝1/H 消融 + 时间外推留出集。只读真实 run 产物。

用法: python agg_revision.py
输出: experiment/results/revision_beta_*.csv, revision_holdout_*.csv 及打印摘要。
仅聚合已产出 metrics.csv 的种子（部分完成也可运行）。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = paths.PKG_ROOT
TIMES = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]
REF_NET = ROOT / "results/results_elift_net_10seeds.csv"   # 主结果 step, 28.39±3.98


def collect(outroot: Path, want: dict):
    """读 outroot 下各 run 的 config.json+metrics.csv，按 seed 聚合。want 为 config 过滤条件。"""
    per_seed = {}
    for run in sorted(outroot.glob("*")):
        cfg_f, met_f = run / "config.json", run / "metrics.csv"
        if not (cfg_f.exists() and met_f.exists()):
            continue
        cfg = json.loads(cfg_f.read_text())
        if any(cfg.get(k) != v for k, v in want.items()):
            continue
        m = pd.read_csv(met_f)
        if len(m) != len(TIMES):
            continue
        seed = int(cfg["seed"])
        # 多种子同 run 目录时取最新（按目录名时间戳排序后覆盖）
        per_seed[seed] = m.set_index("t").reindex(TIMES)
    return per_seed


def As(m):
    return float(m["model_mean_km"].mean())


def summarize(per_seed, label):
    if not per_seed:
        print(f"[{label}] 暂无完成种子")
        return None
    seeds = sorted(per_seed)
    A = np.array([As(per_seed[s]) for s in seeds])
    print(f"[{label}] 完成种子 {seeds}  A_s 均值={A.mean():.2f} sd={A.std(ddof=1) if len(A)>1 else 0:.2f}")
    return seeds, A


def main():
    beta = collect(ROOT / "runs/revision_beta", {"norm_mode": "fixed"})
    hold = collect(ROOT / "runs/revision_holdout", {"split": "time"})
    ref = pd.read_csv(REF_NET)
    ref_seed = {int(s): g.set_index("t").reindex(TIMES) for s, g in ref.groupby("seed")}

    print("=" * 70)
    print("β∝1/H 消融：norm-mode fixed（去 1/H 归一化）vs step（主结果）")
    print("=" * 70)
    bs = summarize(beta, "fixed")
    if bs:
        seeds, Afix = bs
        rows = []
        for s, af in zip(seeds, Afix):
            ar = As(ref_seed[s]) if s in ref_seed else np.nan
            rows.append({"seed": s, "As_fixed": af, "As_step": ar, "diff_fixed_minus_step": af - ar})
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / "results/revision_beta_per_seed.csv", index=False)
        print(df.round(2).to_string(index=False))
        d = df["diff_fixed_minus_step"].dropna()
        if len(d) > 1:
            from scipy import stats
            t, p = stats.ttest_1samp(d, 0.0)
            print(f"配对差(fixed-step): 均值={d.mean():.2f} km, t={t:.2f}, p={p:.4f} (n={len(d)})")
        # 逐时长
        ph = []
        for t in TIMES:
            fx = np.array([beta[s].loc[t, "model_mean_km"] for s in seeds])
            st = np.array([ref_seed[s].loc[t, "model_mean_km"] for s in seeds if s in ref_seed])
            ph.append({"t": t, "fixed_mean": fx.mean(), "fixed_sd": fx.std(ddof=1) if len(fx)>1 else 0,
                       "step_mean": st.mean(), "step_sd": st.std(ddof=1) if len(st)>1 else 0,
                       "diff": fx.mean() - st.mean()})
        ph = pd.DataFrame(ph)
        ph.to_csv(ROOT / "results/revision_beta_per_horizon.csv", index=False)
        print("\n逐时长 (km):")
        print(ph.round(2).to_string(index=False))

    print("\n" + "=" * 70)
    print("时间外推留出集：训练最早50%历元+720h间隔 vs 随机50/50（主结果）")
    print("=" * 70)
    hs = summarize(hold, "time")
    if hs:
        seeds, Atime = hs
        rows = []
        for s, at in zip(seeds, Atime):
            ar = As(ref_seed[s]) if s in ref_seed else np.nan
            rows.append({"seed": s, "As_time": at, "As_random": ar, "diff_time_minus_random": at - ar})
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / "results/revision_holdout_per_seed.csv", index=False)
        print(df.round(2).to_string(index=False))
        ph = []
        for t in TIMES:
            tm = np.array([hold[s].loc[t, "model_mean_km"] for s in seeds])
            sg = np.array([hold[s].loc[t, "base_mean_km"] for s in seeds])
            rd = np.array([ref_seed[s].loc[t, "model_mean_km"] for s in seeds if s in ref_seed])
            ph.append({"t": t, "time_mean": tm.mean(), "time_sd": tm.std(ddof=1) if len(tm)>1 else 0,
                       "sgdp4_time_mean": sg.mean(), "random_mean": rd.mean(),
                       "time_vs_random": tm.mean() - rd.mean()})
        ph = pd.DataFrame(ph)
        ph.to_csv(ROOT / "results/revision_holdout_per_horizon.csv", index=False)
        print("\n逐时长 (km): time=外推HALiK, sgdp4_time=外推集SGDP4基线, random=随机划分HALiK")
        print(ph.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
