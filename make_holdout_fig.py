"""绘制时间外推实验的小图：HALP 与 SGDP4 的平均端点位置误差随预测时长变化。

数据源为真实 run 产物（不手填）：
  experiment/runs/revision_holdout2/*       种子 668-671
  experiment/runs/revision_tune/*_tf0.8_valgap  种子 667
输出：paper/figures/fig_holdout.pdf
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TIMES = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]
ROOT = paths.PKG_ROOT
OUT = ROOT / "paper/figures/fig_holdout.pdf"

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 8


def collect():
    runs = {}
    for d in glob.glob(str(ROOT / "experiment/runs/revision_tune/*/")):
        cfg = json.loads((Path(d) / "config.json").read_text())
        if (cfg.get("split") == "time" and cfg.get("val_gap")
                and cfg.get("train_frac") == 0.8 and (Path(d) / "metrics.csv").exists()):
            runs[cfg["seed"]] = pd.read_csv(Path(d) / "metrics.csv")
    for d in glob.glob(str(ROOT / "experiment/runs/revision_holdout2/*/")):
        cfg = json.loads((Path(d) / "config.json").read_text())
        if (Path(d) / "metrics.csv").exists():
            runs[cfg["seed"]] = pd.read_csv(Path(d) / "metrics.csv")
    return {s: m.set_index("t").reindex(TIMES) for s, m in runs.items()}


def main():
    runs = collect()
    assert len(runs) == 5, f"应有 5 个种子，实际 {sorted(runs)}"
    halp = np.array([[m.loc[t, "model_mean_km"] for t in TIMES] for m in runs.values()])
    base = np.array([[m.loc[t, "base_mean_km"] for t in TIMES] for m in runs.values()])
    hm, hs = halp.mean(0), halp.std(0, ddof=1)
    bm = base.mean(0)

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.fill_between(TIMES, hm - hs, hm + hs, color="#3b6ea5", alpha=0.18, lw=0,
                    label="HALP（外推，±1 标准差）")
    ax.plot(TIMES, hm, "-o", color="#1f4e79", ms=3.2, lw=1.3, label="HALP（外推）")
    ax.plot(TIMES, bm, "--s", color="#8c8c8c", ms=3.0, lw=1.1, label="SGDP4（外推）")

    ax.axvline(24, color="#c0504d", ls=":", lw=0.9)
    ax.annotate("交叉点 24 h", xy=(24, 175), xytext=(30, 45),
                fontsize=7, color="#c0504d",
                arrowprops=dict(arrowstyle="-", color="#c0504d", lw=0.7))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(TIMES)
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "24", "48", "120", "240", "720"])
    ax.minorticks_off()
    ax.set_xlabel("预测时长 (h)")
    ax.set_ylabel("平均端点位置误差 (km)")
    ax.set_xlim(0.42, 860)
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.45)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout(pad=0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print("saved", OUT)
    print("HALP:", np.round(hm, 1).tolist())
    print("SGDP4:", np.round(bm, 1).tolist())


if __name__ == "__main__":
    main()
