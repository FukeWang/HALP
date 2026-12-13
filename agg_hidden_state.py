"""370ep 隐状态臂多 seed 汇总与统计判读（论文采用 off/const/net 三臂）。

【归档说明】ctrl（形式 B 时变控制输入）与 netctrl 联合臂已从论文的方法节与
实验节移除，本脚本仍计算并落盘其 CSV 与配对统计，仅作为「该机制无增益」这一
经验教训的归档证据；论文表格由 emit_latex_tables.py 生成，只读三臂。

口径: --epochs 370 --final-epochs 100 --curriculum --batch 32 --lr 3e-4
      --final-lr 3e-5 --coef-mode frozen（与全部既有 run 严格一致）。
臂定义（由 run tag 唯一决定，不靠猜测）:
  off   = _6dgelu_curr_frozen                （--hid-p 0，无隐状态通道）
  const = _6dgelu_curr_hid8_frozen           （--hid-p 8，h0 为与样本无关的常数）
  net   = _6dgelu_curr_hid8_h0net_frozen     （--hid-p 8，h0=H_θ(z_t0) 逐样本）
  ctrl  = _6dgelu_curr_tctrl_frozen          （--hid-p 0 + 形式 B 时变控制输入）

产出（全部落 <pkg>/results/）:
  hs_per_seed.csv      逐 run 逐档长表（含 6 维速度指标）
  hs_summary.csv       臂 × 档 的跨种子统计（mean/sd/cv/median/min/max）
  hs_pairs.csv         逐 seed 的臂效应（配对比值与绝对差）
  results_elift_{arm}_10seeds.csv  与对比方法 CSV 同格式的主表列
  hs_stats.txt         配对检验 / 方差比 / 收缩诊断 / 风险披露

用法: python agg_hidden_state.py
"""
from __future__ import annotations

import paths

import csv
from pathlib import Path

import numpy as np

RUNS = paths.RUNS_DIR
OUT = paths.RESULTS_DIR
SEEDS = list(range(667, 677))
ARMS = {          # arm -> (run tag 后缀, 中文名)
    "off":   ("_6dgelu_curr_frozen", "无隐状态通道"),
    "const": ("_6dgelu_curr_hid8_frozen", "隐状态+常数 h0"),
    "net":   ("_6dgelu_curr_hid8_h0net_frozen", "隐状态+逐样本 h0"),
    "ctrl":  ("_6dgelu_curr_tctrl_frozen", "形式 B 时变控制"),
}
HORIZONS = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]
COLS = ["t", "n", "base_mean_km", "model_mean_km", "model_median_km",
        "model_rmse_km", "model_vel_rmse_kms", "improvement_pct"]


def pick(arm: str, tag: str, seed: int):
    """取该 (arm, seed) 下唯一完整的 370ep frozen run；多候选取最新。"""
    cands = []
    for d in sorted(RUNS.glob(f"*_e370_*_s{seed}_{tag}")):
        f = d / "metrics.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(f.open()))
        if len(rows) >= 10:
            cands.append((d.name, rows))
    return cands[-1] if cands else None


def load() -> dict:
    data = {}
    for arm, (tag, _) in ARMS.items():
        for seed in SEEDS:
            got = pick(arm, tag, seed)
            if got:
                data[(arm, seed)] = got[1]
    return data


def vec(data, arm, seed, col):
    return np.array([float(r[col]) for r in data[(arm, seed)]])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    seeds_of = {a: [s for s in SEEDS if (a, s) in data] for a in ARMS}

    # 1) 逐 run 逐档长表
    with (OUT / "hs_per_seed.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed"] + COLS)
        for (arm, seed), rows in data.items():
            for r in rows:
                w.writerow([arm, seed] + [r.get(c, "") for c in COLS])

    # 2) 臂 × 档 跨种子统计
    with (OUT / "hs_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "t", "n_seeds", "mean_km", "sd_km", "cv_pct",
                    "median_km", "min_km", "max_km", "spread_x",
                    "vel_rmse_kms_mean"])
        for arm in ARMS:
            ss = seeds_of[arm]
            if not ss:
                continue
            for i, h in enumerate(HORIZONS):
                v = np.array([vec(data, arm, s, "model_mean_km")[i] for s in ss])
                vv = np.array([vec(data, arm, s, "model_vel_rmse_kms")[i] for s in ss])
                w.writerow([arm, h, len(v), f"{v.mean():.3f}",
                            f"{v.std(ddof=1):.3f}" if len(v) > 1 else "",
                            f"{v.std(ddof=1) / v.mean() * 100:.1f}" if len(v) > 1 else "",
                            f"{np.median(v):.3f}", f"{v.min():.3f}", f"{v.max():.3f}",
                            f"{v.max() / v.min():.2f}", f"{vv.mean():.5f}"])

    # 3) 逐 seed 十档均值 + 配对效应
    means = {a: {s: vec(data, a, s, "model_mean_km").mean() for s in seeds_of[a]}
             for a in ARMS}
    with (OUT / "hs_pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed"] + [f"{a}_mean10_km" for a in ARMS]
                   + [f"{b}/{a}_ratio" for a, b in
                      (("off", "const"), ("off", "net"), ("off", "ctrl"))])
        for s in SEEDS:
            row = [s] + [f"{means[a][s]:.3f}" if s in means[a] else "" for a in ARMS]
            for a, b in (("off", "const"), ("off", "net"), ("off", "ctrl")):
                row.append(f"{means[b][s] / means[a][s]:.3f}"
                           if s in means[a] and s in means[b] else "")
            w.writerow(row)

    # 4) 主表格式 CSV（E-Lift 列的三种臂）
    FIELDS = ["seed", "t", "n_test", "baseline_mean_km", "baseline_median_km",
              "model_mean_km", "model_median_km", "model_rmse_km", "improvement_pct"]
    for arm in ARMS:
        rows = []
        for s in seeds_of[arm]:
            for r in data[(arm, s)]:
                rows.append({"seed": s, "t": r["t"], "n_test": r["n"],
                             "baseline_mean_km": r["base_mean_km"],
                             "baseline_median_km": "",
                             "model_mean_km": r["model_mean_km"],
                             "model_median_km": r["model_median_km"],
                             "model_rmse_km": r["model_rmse_km"],
                             "improvement_pct": r["improvement_pct"]})
        with (OUT / f"results_elift_{arm}_10seeds.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    # 5) 统计判读
    lines = []
    p = lines.append

    def paired(a, b):
        ss = [s for s in SEEDS if s in means[a] and s in means[b]]
        if len(ss) < 2:
            return None
        x = np.array([means[a][s] for s in ss])
        y = np.array([means[b][s] for s in ss])
        lr = np.log(y / x)
        t = lr.mean() / (lr.std(ddof=1) / np.sqrt(len(lr)))
        return dict(n=len(ss), seeds=ss, ratios=y / x, x=x, y=y,
                    logmean=float(np.exp(lr.mean())), t=float(t),
                    sl=float(np.polyfit(x, y, 1)[0]),
                    ic=float(np.polyfit(x, y, 1)[1]),
                    r_xy=float(np.corrcoef(x, y)[0, 1]),
                    r_xr=float(np.corrcoef(x, y / x)[0, 1]))

    p("=" * 78)
    p("370ep 隐状态四臂 · 十档均值 mean10 (km)")
    p("=" * 78)
    hdr = f"{'seed':>5} | " + " | ".join(f"{a:>7}" for a in ARMS)
    p(hdr)
    for s in SEEDS:
        p(f"{s:>5} | " + " | ".join(
            f"{means[a][s]:7.2f}" if s in means[a] else f"{'-':>7}" for a in ARMS))
    p("")
    for a in ARMS:
        v = np.array(list(means[a].values()))
        if len(v):
            p(f"pooled {a:>5}: n={len(v)} mean={v.mean():.2f} "
              f"sd={v.std(ddof=1):.2f} CV={v.std(ddof=1) / v.mean() * 100:.0f}% "
              f"median={np.median(v):.2f} min={v.min():.2f} max={v.max():.2f} "
              f"spread={v.max() / v.min():.2f}x")
    p("")
    p("=" * 78)
    p("配对效应（逐 seed 十档均值的对数比；t 检验 n 较小仅供量级参考）")
    p("=" * 78)
    for a, b in (("off", "const"), ("off", "net"), ("off", "ctrl")):
        st = paired(a, b)
        if not st:
            p(f"{b} vs {a}: 可用配对不足")
            continue
        p(f"{b} vs {a}: n={st['n']} seeds={st['seeds']}")
        p(f"  per-seed ratio={np.round(st['ratios'], 3)}")
        p(f"  logmean={st['logmean']:.3f} ({st['logmean'] * 100 - 100:+.1f}%) "
          f"配对t={st['t']:.2f}")
        p(f"  收缩诊断: corr(x,y)={st['r_xy']:.2f} 斜率={st['sl']:.3f} "
          f"截距={st['ic']:.1f}  corr(x,ratio)={st['r_xr']:.2f}")
        if st["n"] > 1:
            fv = st["x"].var(ddof=1) / st["y"].var(ddof=1)
            p(f"  方差比 F={fv:.1f} (var_{a}={st['x'].var(ddof=1):.2f}, "
              f"var_{b}={st['y'].var(ddof=1):.2f})")
        p("")
    p("=" * 78)
    p("风险披露")
    p("=" * 78)
    p("(a) 种子 667/669 为全部超参/消融的定型种子，与评测集重叠，存在选择偏置；")
    p("(b) 种子 670-673 原为 57ep 批选取、复用于 370ep 批，未重新预注册；")
    p("(c) 臂间比较未做多重比较校正；逐 seed 可用配对数偏小，")
    p("    以观测 log-ratio 标准差估计，检出 15% 臂效应所需配对数约 30；")
    p("(d) E-Lift 主表采用 net 臂（逐样本 h0），其价值须以跨种子散布（而非")
    p("    均值优越）表述，均值差异不显著时不得作优越性主张。")
    (OUT / "hs_stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n写出: hs_per_seed.csv / hs_summary.csv / hs_pairs.csv / "
          f"results_elift_*.csv / hs_stats.txt  → {OUT}")


if __name__ == "__main__":
    main()
