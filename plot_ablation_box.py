"""消融五臂箱型图：逐种子十档均值，对数纵轴。

沿用 make_paper_figures.py 的 DORMA 视觉语言（本文主配置红、基线冷色、
y 轴点状浅网格、四边框）。无课程臂两个种子训练发散、无 metrics.csv，
箱体按完成的八个种子统计，发散数在图内标注。
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from make_paper_figures import (  # noqa: E402
    OUT, RUNS, C_RED, C_BLUE, C_ORANGE, C_VIOL, C_GRAY, C_INK, C_EDGE,
    FS, apply_dorma_style, tidy,
)

ARMS = [
    ("net", "full", "*_d32_e370_*_s6??__6dgelu_curr_hid8_h0net_frozen", C_RED),
    ("off", "no\nhidden", "*_d32_e370_*_s6??__6dgelu_curr_frozen", C_BLUE),
    ("const", "constant\n$h_0$", "*_d32_e370_*_s6??__6dgelu_curr_hid8_frozen", C_ORANGE),
    ("nocurr", "no\ncurr.", "*_d32_e370_*_s6??__6dgelu_hid8_h0net_frozen", C_GRAY),
    ("nolit", "identity\nenc./dec.",
     "*_d6_e370_*_s6??__6dgelu_curr_hid8_h0net_frozen_nolit", C_VIOL),
]


def tint(color: str, frac: float = 0.26) -> tuple:
    """颜色与白色按 frac 混合；EPS 不支持 alpha，改用实色保证各格式一致。"""
    r, g, b = to_rgb(color)
    return (1 - frac * (1 - r), 1 - frac * (1 - g), 1 - frac * (1 - b))


def seed_means(pattern: str) -> np.ndarray:
    """逐 run 取十档 model_mean_km 的均值；缺 metrics.csv 视为未完成。"""
    vals = []
    for d in sorted(glob.glob(str(RUNS / pattern))):
        f = os.path.join(d, "metrics.csv")
        if not os.path.exists(f):
            continue
        rows = list(csv.DictReader(open(f)))
        if len(rows) >= 10:
            vals.append(float(np.mean([float(r["model_mean_km"]) for r in rows])))
    return np.array(vals)


def main() -> None:
    apply_dorma_style()
    data = [(lab, seed_means(pat), col) for _, lab, pat, col in ARMS]
    n_total = {a[0]: len(seed_means(a[2])) for a in ARMS}

    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    bp = ax.boxplot(
        [v for _, v, _ in data], positions=range(1, len(data) + 1),
        widths=0.55, patch_artist=True, showfliers=True,
        medianprops=dict(color=C_INK, lw=1.6),
        whiskerprops=dict(color=C_EDGE, lw=0.9),
        capprops=dict(color=C_EDGE, lw=0.9),
        flierprops=dict(marker="o", markersize=3.4, markerfacecolor="white",
                        markeredgecolor=C_EDGE, markeredgewidth=0.9),
    )
    rs = np.random.RandomState(0)
    for i, ((_, v, col), patch) in enumerate(zip(data, bp["boxes"]), start=1):
        patch.set_facecolor(tint(col))
        patch.set_edgecolor(col)
        patch.set_linewidth(1.1)
        ax.scatter(i + rs.uniform(-0.13, 0.13, len(v)), v, s=9, color=col,
                   alpha=1.0, lw=0, zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(8, 4.0e4)
    ax.set_yticks([10, 100, 1e3, 1e4])
    ax.set_yticklabels(["10", "100", "10³", "10⁴"])
    ax.set_xticks(range(1, len(data) + 1))
    ax.set_xticklabels([lab for lab, _, _ in data], fontsize=FS - 2)
    ax.set_ylabel("10-horizon mean error (km)")
    tidy(ax)

    # 无课程臂：标注两个发散种子（不进入箱体）
    ax.text(4, 1.55e4, "2/10 non-finite", ha="center", va="bottom",
            fontsize=FS - 3, color=C_INK)

    fig.savefig(OUT / "fig12_ablation_box.pdf")
    fig.savefig(OUT / "fig12_ablation_box.eps", transparent=True)
    fig.savefig(OUT / "fig12_ablation_box.png", dpi=300)
    print("写出 fig12_ablation_box.{pdf,eps,png}")
    for lab, v, _ in data:
        print(f"  {lab:>14}: n={len(v):2d} median={np.median(v):9.1f} "
              f"range={v.min():.1f}-{v.max():.1f}")


if __name__ == "__main__":
    main()
