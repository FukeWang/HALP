"""消融五臂汇总：net 参考 + off / const / nocurr / nolit。

口径与主表严格一致：仅取 e370 的完整 run，逐 run 读 metrics.csv 的十档
model_mean_km，逐 seed 取十档均值，再跨 seed 汇总。

臂（由 run tag 唯一决定）:
  net    = _6dgelu_curr_hid8_h0net_frozen        （参考：d=32, p=8, h0=H(z0), 十级课程）
  off    = _6dgelu_curr_frozen                  （--hid-p 0）
  const  = _6dgelu_curr_hid8_frozen             （--hid-p 8 --h0-mode const）
  nocurr = _6dgelu_hid8_h0net_frozen             （去掉 --curriculum）
  nolit  = _6dgelu_curr_hid8_h0net_frozen_nolit  （--lift-mode identity --d-lift 6）

产出:
  experiment/results/ablation_summary.csv  臂 × seed 的十档均值 + 跨种子统计
  stdout                                   LaTeX 表体（均值 / 跨种子 sd / 相对 net）
"""
from __future__ import annotations

import paths

import csv
import math
from pathlib import Path

import numpy as np

RUNS = paths.RUNS_DIR
OUT = paths.RESULTS_DIR
SEEDS = list(range(667, 677))
HORIZONS = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]
ARMS = {   # arm -> (run tag 后缀, 升维维数 d)
    "net": ("_6dgelu_curr_hid8_h0net_frozen", 32),
    "off": ("_6dgelu_curr_frozen", 32),
    "const": ("_6dgelu_curr_hid8_frozen", 32),
    "nocurr": ("_6dgelu_hid8_h0net_frozen", 32),
    "nolit": ("_6dgelu_curr_hid8_h0net_frozen_nolit", 6),
}
LABEL = {"net": "net（参考）", "off": "off", "const": "const",
         "nocurr": "无课程", "nolit": "恒等提升"}


def pick(tag: str, d: int, seed: int):
    """取该 (arm, seed) 下最新的完整 e370 run；d 必须精确匹配，避免把容量
    敏感性扫描的 d≠32 目录误当作主配置（历史脚本按名字取最新会踩此坑）。"""
    cands = []
    for p in sorted(RUNS.glob(f"*_d{d}_e370_*_s{seed}_{tag}")):
        f = p / "metrics.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(f.open()))
        if len(rows) >= 10:
            cands.append(rows)
    return cands[-1] if cands else None


def main() -> None:
    means, per_h = {}, {}
    for arm, (tag, d) in ARMS.items():
        for s in SEEDS:
            rows = pick(tag, d, s)
            if rows is None:
                continue
            v = np.array([float(r["model_mean_km"]) for r in rows])
            means[(arm, s)] = float(v.mean())
            per_h[(arm, s)] = v

    with (OUT / "ablation_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed"] + [f"t{h}" for h in HORIZONS] + ["mean10_km"])
        for (arm, s), v in per_h.items():
            w.writerow([arm, s] + [f"{x:.4f}" for x in v] + [f"{means[(arm, s)]:.3f}"])

    print(f"{'arm':>8} {'n':>3} {'mean10':>9} {'sd':>8} {'min':>8} {'max':>8} {'vs net':>9} {'t':>7}")
    for arm in ARMS:
        v = np.array([means[(arm, s)] for s in SEEDS if (arm, s) in means])
        if len(v) == 0:
            print(f"{arm:>8} {0:>3}   (无完整 run)")
            continue
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        # 配对对数比：仅用 net 与该方法共同可用的种子
        ss = [s for s in SEEDS if (arm, s) in means and ("net", s) in means]
        if arm != "net" and len(ss) > 1:
            lr = np.array([math.log(means[(arm, s)] / means[("net", s)]) for s in ss])
            t = lr.mean() / (lr.std(ddof=1) / math.sqrt(len(lr)))
            ratio, tstr = f"{100 * (math.exp(lr.mean()) - 1):+.1f}%", f"{t:.2f}"
        else:
            ratio, tstr = "—", "—"
        print(f"{arm:>8} {len(v):>3} {v.mean():9.2f} {sd:8.2f} {v.min():8.2f} "
              f"{v.max():8.2f} {ratio:>9} {tstr:>7}")


if __name__ == "__main__":
    main()
