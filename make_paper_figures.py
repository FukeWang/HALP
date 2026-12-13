"""论文配图流水线（视觉语言全面对齐 DORMA 论文配图）：结果图 PDF/EPS/PNG。

风格规范（常量取自 wfk@100.97.188.45:~/DORMA 的绘图脚本，见下方常量区）:
  - 图内一律英文（无中文）；本文方法用强调红 #CC0000 加粗，基线一律冷色；
  - 折线：右下浅灰柔化投影（偏移 1.8pt、α0.15）、仅 y 轴点状网格（α0.35）、
    四边框保留、无框图例置于空白角；
  - 矩阵：行标签横写、列头贴近绘图区；相对量用蓝↔橙发散色标（1× 居中性白）；
  - 输出 PDF（论文用）+ EPS（透明背景）+ PNG（校样）。

本脚本产物:
  fig1_main_results    七方法主结果：均值与中位数双面板
  fig7_matrix_radar    左：(a) 双口径相对误差三角剖面矩阵；右：(b) 相对解析锚点
                       的能力剖面。两图合并为左右双 panel（原 fig7_improve_matrix
                       与 fig8_radar 各自独立成图时互为重复视图，已合并）。
  fig8_sensitivity     三参数控制变量敏感性（MLP 宽度 h / 隐状态维数 p / 提升维数
                       d）：三列散点 + 同取值中位线 + 默认值竖虚线 + 大误差运行标注。
  fig9_sens_horizon    逐档（10 horizon）细粒度补充：4 档几何 × 参数 的误差曲线。

其余结果图见 dorma_figs.py（fig3 三臂+锚点折线 / fig5 RTN 分解 / fig6 ECDF），
矢量示意图（fig10 架构 / fig11 研究总览）改由 TikZ 源编译，见
build_tikz_figures.py（源在 paper/figures/tikz/）。
注意（2026-10-17 的图表去重）：除本图的合并外，原 fig9_ablation 亦已删除——
它只是表 tab:hidden 的「均值/跨种子 sd」两列的横条重述，是表的严格子集、无独有
信息；早期版本的「绝对误差矩阵」图（fig2_error_matrix）已删除——其内容与列折线
图（fig1）及三臂折线（fig3）完全重复，且版式沿用 DORMA 之前的旧布局。

数据来源:
  experiment/results/results_{orbitnet,itransformer,node,gen,10seeds}_10seeds.csv
    （六个对比方法，10 seeds × 10 档）
  experiment/results/results_elift_{off,const,net}_10seeds.csv
    （HALiK 三臂，由 agg_hidden_state.py 生成；ctrl 臂已从论文移除，CSV 仅归档）
  锚点中位数一律取对比方法 CSV 的 baseline_median_km 列（HALiK 的 CSV 该列为空）。

用法:
  python make_paper_figures.py            # 全部（fig1_main_results / fig7_matrix_radar）
  python make_paper_figures.py --only metrics
"""
from __future__ import annotations

import paths

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402

RES = paths.RESULTS_DIR
OUT = paths.PKG_ROOT / "plots" / "final"
RUNS = paths.RUNS_DIR
HORIZONS = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]
HLAB = ["0.5", "1", "2", "5", "10", "24", "48", "120", "240", "720"]

# ── 视觉语言：对齐 wfk@100.97.188.45:~/DORMA 的论文配图 ─────────────────
# 常量取自该仓库 misc_experiments/plot_exp_figs.py 与
# temp/cumulative_20261003/plot_cumulative_redraw.py（2026-10-14 版）。
# DORMA 的惯例是「本文方法=强调红 #CC0000（lw 加粗）、基线=冷色」，此处
# 沿用：HALiK(net) 取 #CC0000，基线全部冷色。
C_RED = "#CC0000"        # HALiK（本文方法，强调）
C_BLUE = "#3E7CB1"       # 中蓝（arm off / 次强调）
C_ORANGE = "#E08A2E"     # 橙（arm const）
C_DBLUE = "#0000BF"      # 深蓝（DORMA TimePro）
C_LBLUE = "#79BEDF"      # 浅蓝
C_VIOL = "#EE82EE"       # 紫
C_GRAY = "#8A8A8A"       # 中性灰（SGP4 锚点）
C_GOLD = "#C9A227"       # 金（NODE-RBF）
C_INK, C_EDGE = "#2B2B2B", "#4D4D4D"
C_CYAN = C_BLUE           # 兼容旧名（arm off）
C_FILL_T = "#F7F7F8"
SHADOW = "0.15"           # DORMA 右下投影色
PALETTE = {
    "HALiK (net)": C_RED,
    "HALiK (off)": C_BLUE,
    "HALiK (const)": C_ORANGE,
    "C25-Gen": C_DBLUE,
    "C25-Spc": C_LBLUE,
    "SGP4": C_GRAY,
    "OrbitNet": C_VIOL,
    "iTransformer": "#B0AEA5",
    "NODE-RBF": C_GOLD,
}
ARM_COLOR = {"net": C_RED, "off": C_BLUE, "const": C_ORANGE}
LW, ALPHA = 1.8, 0.95         # 基线线宽 / 线透明度（DORMA 1.2--1.7、≈0.9）
LW_EMP = 2.6                  # 本文方法的加粗线宽（DORMA 强调档 1.7）
FS, GRID_A = 11, 0.35         # DORMA：字号 8.5--11、y 轴点状网格 α0.35
GRID_KW = dict(ls=":", color="0.72", lw=0.7)   # DORMA 网格样式
# DORMA 式色图：相对量用蓝↔橙发散（对应 three_panel(a) 的比值矩阵）
CMAP_DIV = LinearSegmentedColormap.from_list(
    "dorma_div", ["#21618C", "#5DADE2", "#AED6F1", "#F7F7F5",
                  "#F5CBA7", "#E08A2E", "#B9770E"])
DORMA = True                  # 风格开关


def apply_dorma_style() -> None:
    """统一 rcParams（DORMA 视觉语言）：无衬线族 + cm 数学字体、200 dpi、
    PDF 字体嵌入（fonttype 42）、四边框保留、紧凑留白 0.06。"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "cm",
        "figure.dpi": 200,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": FS,
        "axes.titlesize": FS, "axes.titleweight": "bold",
        "axes.labelsize": FS, "xtick.labelsize": FS - 1,
        "ytick.labelsize": FS - 1, "legend.fontsize": FS - 1,
        "axes.edgecolor": C_EDGE, "axes.linewidth": 0.9,
        "xtick.color": C_INK, "ytick.color": C_INK, "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "axes.labelcolor": C_INK, "text.color": C_INK,
        "lines.linewidth": LW, "lines.solid_capstyle": "round",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
        "legend.frameon": False,
    })


def tidy(ax, ygrid: bool = True, xgrid: bool = False) -> None:
    """DORMA 式收尾：保留四边框，网格置底，默认只画 y 轴点状网格
    （DORMA 的折线/累积图均为 ls=':' 的横向浅网格）。"""
    ax.grid(False)
    if ygrid:
        ax.grid(axis="y", **GRID_KW)
    if xgrid:
        ax.grid(axis="x", **GRID_KW)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def shadow_tf(ax, dx: float = 1.8, dy: float = -1.8):
    """DORMA 同款「右下深色投影」变换：数据坐标 +(dx,dy) 点。"""
    return ax.transData + ScaledTranslation(
        dx / 72.0, dy / 72.0, ax.figure.dpi_scale_trans)


def plot_shadow(ax, x, y, **kw):
    """先画偏移暗线、再画主线（DORMA 图 5/累积图的柔化投影：颜色 0.15、
    透明度 0.15，绝不与主线同透明度——否则投影会被读成第二条数据线）。"""
    ax.plot(x, y, color=SHADOW, alpha=0.15, zorder=2.7,
            lw=kw.get("lw", LW), ls=kw.get("ls", "-"), marker=kw.get("marker"),
            ms=kw.get("ms", 0), transform=shadow_tf(ax))
    return ax.plot(x, y, zorder=3, **kw)


def scatter_shadow(ax, x, y, s=None, **kw):
    """散点的右下双投影响应（DORMA 泡泡图：两层 0.10/0.07 黑点）。"""
    tf = shadow_tf(ax)
    ax.scatter(x, y, s=s, color="k", alpha=0.10, edgecolors="none",
               zorder=2.0, transform=tf)
    ax.scatter(x, y, s=s, color="k", alpha=0.07, edgecolors="none",
               zorder=2.1, transform=shadow_tf(ax, 2.6, -2.6))
    return ax.scatter(x, y, s=s, zorder=3, **kw)


# ── 数据装载 ────────────────────────────────────────────────────────────
def load_csv(path: Path) -> dict:
    """→ {seed: {t: row}}；缺文件返回 {}。"""
    if not path.exists():
        return {}
    out: dict = {}
    for r in csv.DictReader(path.open()):
        out.setdefault(int(r["seed"]), {})[float(r["t"])] = r
    return out


def curve(d: dict, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (逐档跨种子均值, sd, n_seeds)。"""
    seeds = sorted(d)
    if not seeds:
        return np.zeros(10), np.zeros(10), np.zeros(10, dtype=int)
    M = np.array([[float(d[s][h][col]) for h in HORIZONS] for s in seeds])
    sd = M.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(10)
    return M.mean(axis=0), sd, np.full(10, len(seeds))


def seed_mean10(d: dict) -> dict:
    """→ {seed: 十档均值}。"""
    return {s: float(np.mean([float(d[s][h]["model_mean_km"]) for h in HORIZONS]))
            for s in sorted(d) if len(d[s]) == 10}


def load_base(path: Path) -> dict:
    """锚点 SGP4 列 → 与 load_csv 同构，便于复用 curve()。
    主表格式 CSV 用 baseline_mean_km，run 的 metrics.csv 用 base_mean_km。"""
    d = load_csv(path)
    out = {}
    for s, v in d.items():
        out[s] = {}
        for h, r in v.items():
            key = "baseline_mean_km" if "baseline_mean_km" in r else "base_mean_km"
            out[s][h] = {**r, "model_mean_km": r[key]}
    return out


def collect():
    m = {
        # 锚点：各方法 CSV 共享同一批测试窗口，取任一文件的 base 列即可
        "SGP4": load_base(RES / "results_orbitnet_10seeds.csv"),
        "C25-Gen": load_csv(RES / "results_gen_10seeds.csv"),
        "C25-Spc": load_csv(RES / "results_10seeds.csv"),
        "OrbitNet": load_csv(RES / "results_orbitnet_10seeds.csv"),
        "NODE-RBF": load_csv(RES / "results_node_10seeds.csv"),
        "iTransformer": load_csv(RES / "results_itransformer_10seeds.csv"),
        "HALiK (net)": load_csv(RES / "results_elift_net_10seeds.csv"),
        "HALiK (off)": load_csv(RES / "results_elift_off_10seeds.csv"),
    }
    arms = {a: load_csv(RES / f"results_elift_{a}_10seeds.csv")
            for a in ("off", "const", "net")}
    return m, arms


# ── 图 1：均值与中位数双面板（DORMA 折线语言：投影 + 点网格 + 顶图例）──
def fig_curves(m, arms):
    """七方法的均值与中位数双面板；横轴使用真实预测时长的对数坐标。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5), sharex=True)
    x = np.asarray(HORIZONS, dtype=float)
    display = {"SGP4": "SGDP4", "OrbitNet": "OrbitNet-adapt",
               "iTransformer": "iTransformer-adapt", "HALiK (net)": "HALiK"}
    order = ["NODE-RBF", "iTransformer", "C25-Spc", "OrbitNet", "C25-Gen",
             "SGP4", "HALiK (net)"]
    for j, (ax, col, title) in enumerate(zip(
            axes, ["model_mean_km", "model_median_km"],
            ["(a) Mean spatial error", "(b) Median spatial error"])):
        for name in order:
            if not m[name]:
                continue
            mu, sd, _ = curve(m[name], col)
            emp = name == "HALiK (net)"
            plot_shadow(ax, x, mu, color=PALETTE[name],
                        lw=LW_EMP if emp else LW, alpha=1.0 if emp else ALPHA,
                        marker="o", ms=4.6 if emp else 3.6, mec="white", mew=0.8,
                        label=display.get(name, name))
            if emp and j == 0:
                ax.fill_between(x, np.maximum(mu - sd, 1e-2), mu + sd,
                                color=PALETTE[name], alpha=0.13, lw=0, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(HLAB)
        ax.set_xlabel("$H$ (h)")
        ax.set_ylabel("spatial error (km)")
        ax.set_title(title, loc="left")
        tidy(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", fontsize=FS - 3,
               handlelength=1.9, columnspacing=1.1, labelspacing=0.35)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    p = OUT / "fig1_main_results.pdf"
    fig.savefig(p)
    fig.savefig(OUT / "fig1_main_results.eps", transparent=True)
    fig.savefig(OUT / "fig1_main_results.png", dpi=200)
    plt.close(fig)
    return p


# ── 图 7：相对尺度双 panel（左矩阵 + 右雷达，复刻 DORMA 三角格与 radar 版式）──
def method_mean_median():
    """七方法的逐档 (mean, median) 矩阵（km×10 档）。锚点两列取对比方法
    CSV 的 baseline_*（同一批测试窗口、与本文方法无关）；HALiK 的 CSV 中
    baseline_median_km 列为空，故锚点中位数不能从同一文件取。"""
    src = load_csv(RES / "results_orbitnet_10seeds.csv")
    names, MM, Md = ["SGP4"], [curve(src, "baseline_mean_km")[0]], \
        [curve(src, "baseline_median_km")[0]]
    for nm, f in [("C25-Spc", "results_10seeds.csv"),
                  ("C25-Gen", "results_gen_10seeds.csv"),
                  ("OrbitNet", "results_orbitnet_10seeds.csv"),
                  ("iTransformer", "results_itransformer_10seeds.csv"),
                  ("NODE-RBF", "results_node_10seeds.csv")]:
        d = load_csv(RES / f)
        names.append(nm)
        MM.append(curve(d, "model_mean_km")[0])
        Md.append(curve(d, "model_median_km")[0])
    d = load_csv(RES / "results_elift_net_10seeds.csv")
    names.append("HALiK (net)")
    MM.append(curve(d, "model_mean_km")[0])
    Md.append(curve(d, "model_median_km")[0])
    return names, np.array(MM), np.array(Md)


def draw_matrix_improve(ax, names, MM, Md):
    r"""在给定 axes 上画「相对本文主配置」的双口径比值矩阵（三角剖面 +
    对数发散色标），返回归一化对象供外部配色条。

    单元格沿对角线分为两半：上左三角 = 均值口径、下右三角 = 中位数口径；
    颜色变量为 $\log_{10}$（该方法误差 / 本文主配置误差），>1 表示本文更优。
    """
    ke = names.index("HALiK (net)")
    Rm = np.maximum(MM / MM[ke], 1e-3)      # 误差比：>1 表示本文方法更优
    Rd = np.maximum(Md / Md[ke], 1e-3)
    Lm, Ld = np.log10(Rm), np.log10(Rd)     # 以 log10 误差比作为色彩变量
    # 双侧线性归一（TwoSlopeNorm）：把 1× 精确锁在中性白，两侧各 2/3 个数量级
    norm = TwoSlopeNorm(vmin=-2.0, vmax=3.0, vcenter=0.0)
    for i in range(len(names)):
        for j in range(10):
            tl = [(j, i), (j + 1, i), (j, i + 1)]        # 上左三角 = 均值口径
            br = [(j, i + 1), (j + 1, i), (j + 1, i + 1)]  # 下右三角 = 中位数口径
            for tri, v in ((tl, Lm[i, j]), (br, Ld[i, j])):
                ax.add_patch(Polygon(tri, closed=True, lw=0.7, ec="white",
                                     fc=CMAP_DIV(norm(v)), zorder=3))
    ax.set_xlim(0, 10)
    ax.set_ylim(len(names), 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(10) + 0.5)
    ax.set_xticklabels(HLAB, fontweight="bold")
    ax.set_yticks(np.arange(len(names)) + 0.5)
    ax.set_yticklabels(names, fontweight="bold")
    ax.tick_params(length=0)
    ax.set_xlabel("$H$ (h)")
    ax.grid(False)
    for lb in ax.get_yticklabels():          # 本文方法行用强调红标出
        if lb.get_text() == "HALiK (net)":
            lb.set_color(C_RED)
    # 单元格键（DORMA 版式）：一个小方格沿对角线分成两半，置于矩阵右上方
    ks, kx, ky = 0.92, 8.09, -1.28
    ax.add_patch(Polygon([(kx, ky), (kx + ks, ky), (kx, ky + ks)], closed=True,
                         fc="white", ec=C_EDGE, lw=0.9, clip_on=False, zorder=5))
    ax.add_patch(Polygon([(kx, ky + ks), (kx + ks, ky), (kx + ks, ky + ks)],
                         closed=True, fc="white", ec=C_EDGE, lw=0.9,
                         clip_on=False, zorder=5))
    ax.text(kx + 0.12, ky + 0.16, "mean", fontsize=FS - 4, ha="left",
            va="top", clip_on=False, zorder=6)
    ax.text(kx + ks - 0.06, ky + ks - 0.06, "median", fontsize=FS - 4,
            ha="right", va="bottom", clip_on=False, zorder=6)
    return norm


def add_ratio_colorbar(fig, ax, norm):
    """把上式的对数发散色标做成独立色条（1× 居中，刻度 0.01×--1000×）。"""
    sm = ScalarMappable(norm=norm, cmap=CMAP_DIV)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.032, pad=0.015)
    cb.set_ticks([-2, -1, 0, 1, 2, 3])
    cb.set_ticklabels(["$0.01\\times$", "$0.1\\times$", "$1\\times$",
                       "$10\\times$", "$100\\times$", "$1000\\times$"])
    cb.minorticks_off()
    cb.set_label("error ratio vs. HALiK")
    cb.ax.tick_params(labelsize=FS - 4)
    return cb


def draw_radar(ax, m):
    r"""在给定极坐标 axes 上画「相对解析锚点」的全档能力剖面。

    半径 = $\log_{10}$(锚点误差 / 该方法误差)，越大越好；半径 0 处（虚线圆）
    = 与解析锚点持平。本文方法用强调红加粗 + 淡色填充；不留 axes 级图例，
    由调用方在整图底部放一条共享图例（两 panel 的图例项与内容互不冲突）。
    """
    anchor = curve(m["SGP4"], "model_mean_km")[0]
    order = ["C25-Spc", "C25-Gen", "OrbitNet", "iTransformer", "NODE-RBF",
             "HALiK (net)"]
    ang = np.linspace(0, 2 * np.pi, len(HORIZONS), endpoint=False).tolist()
    ang += ang[:1]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for nm in order:
        mu = curve(m[nm], "model_mean_km")[0]
        r = np.clip(np.log10(anchor / np.maximum(mu, 1e-2)), -1.6, 1.75)
        rr = np.append(r, r[0])
        emp = nm == "HALiK (net)"
        ax.plot(ang, rr, color=PALETTE[nm], lw=LW_EMP if emp else LW,
                alpha=1.0 if emp else ALPHA, label=nm, zorder=3)
        if emp:
            ax.fill(ang, rr, color=PALETTE[nm], alpha=0.10, zorder=1)
    ax.plot(ang, [0] * len(ang), ls=":", color="0.35", lw=1.1, zorder=2)
    ax.set_ylim(-1.6, 1.75)
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_yticklabels([])          # 径向刻度文字统一并入单条注释，避免与曲线交叠
    ax.text(np.deg2rad(48), 0.14, "dotted circle = anchor level ($1\\times$)",
            fontsize=FS - 3, ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.4), zorder=6)
    ax.set_thetagrids(np.degrees(ang[:-1]), HLAB)
    ax.tick_params(axis="x", pad=2)
    ax.grid(color="0.82", lw=0.7, ls=":")
    ax.set_axisbelow(True)
    ax.spines["polar"].set_color("0.72")


def fig_matrix_radar(m, arms):
    """左 panel = 双口径比值矩阵，右 panel = 相对锚点能力剖面。

    两图同源于表 tab:allmethods / tab:median 的相对折算，原先各占一整张
    figure 属重复视图（2026-10-17 合并）；合并后整图底部放一条共享图例，
    使极坐标 panel 不再需要外挂图例、宽度专用于剖面本身。
    """
    names, MM, Md = method_mean_median()
    fig = plt.figure(figsize=(11.8, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.13,
                          left=0.045, right=0.985, top=0.90, bottom=0.155)
    axL = fig.add_subplot(gs[0, 0])
    add_ratio_colorbar(fig, axL, draw_matrix_improve(axL, names, MM, Md))
    axL.set_title("(a) SCD-ML: error ratio matrix", loc="left", pad=6)

    axR = fig.add_subplot(gs[0, 1], projection="polar")
    draw_radar(axR, m)
    axR.set_title("(b) SCD-ML: ratio to the analytic anchor "
                  "(outside = better)", loc="left", pad=14)

    h_, l_ = axR.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=6,
               fontsize=FS - 3, handlelength=1.7, columnspacing=1.2,
               frameon=False)
    # 极坐标 axes 与 tight_layout 不兼容（会触发 userwarning 且不生效），
    # 版式由上面 gridspec 的 left/right/top/bottom 直接控制。
    p = OUT / "fig7_matrix_radar.pdf"
    fig.savefig(p)
    fig.savefig(OUT / "fig7_matrix_radar.eps", transparent=True)
    fig.savefig(OUT / "fig7_matrix_radar.png", dpi=200)
    plt.close(fig)
    return p


# ── 图 8 / 9：三参数控制变量敏感性（数据源 = agg_sensitivity.py 的 CSV）────
SENS_XLAB = {-2: r"$\times\frac{1}{4}$", -1: r"$\times\frac{1}{2}$",
             0: r"$\times1$", 1: r"$\times2$"}
RATIO_COL = {0.0: C_RED, -2.0: C_BLUE, -1.0: C_ORANGE, 1.0: C_VIOL}


def _sens_load():
    """读聚合脚本产出：逐 seed 十档均值 / 配置级统计 / 配置×档统计。"""
    per, conf, summ = {}, {}, {}
    fp, fc, fs = (RES / "sens_pairs.csv", RES / "sens_configs.csv",
                  RES / "sens_summary.csv")
    if fc.exists():
        conf = {r["label"]: r for r in csv.DictReader(fc.open())}
    if fp.exists():
        rows = list(csv.DictReader(fp.open()))
        if rows:
            labs = [c[:-len("_mean10_km")] for c in rows[0]
                    if c.endswith("_mean10_km")]
            per = {lb: {} for lb in labs}
            for r in rows:
                for lb in labs:
                    v = r.get(f"{lb}_mean10_km", "")
                    if v:
                        per[lb][int(r["seed"])] = float(v)
    if fs.exists():
        for r in csv.DictReader(fs.open()):
            summ[(r["label"], float(r["t"]))] = r
    return per, conf, summ


def _sens_levels(param: str):
    """→ [(label, x=log2(档位/默认), is_base), ...]（按档位升序）。
    三参数的档位集合均为 ¼/½/1×/2×，故三列共享同一组 x。"""
    from run_sensitivity import BASE as B, LEVELS as L, label_of
    out = []
    for lv in L[param]:
        if lv == B[param]:
            out.append(("base", 0.0, True))
        else:
            out.append((label_of(param, lv),
                        float(np.log2(lv / B[param])), False))
    return out


SENS_PANELS = [("hidden", "(a) MLP width  $h$"),
               ("hid_p", "(b) hidden-state dim  $p$"),
               ("d", "(c) lift dim  $d$")]


def fig_sens_scatter():
    """三列容量扫描：逐次跨时长平均误差散点、中位线与默认配置。
    大误差阈值在 agg_sensitivity.py 中定义，图内仅报告超过阈值的运行次数。"""
    per, conf, _ = _sens_load()
    if not per or not conf:
        print("[sens] 缺 sens_pairs.csv / sens_configs.csv，跳过 fig8")
        return None
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.3), sharey=True, sharex=True)
    for ax, (param, title) in zip(axes, SENS_PANELS):
        lv = _sens_levels(param)
        for lab, x, isb in lv:
            vals = list(per.get(lab, {}).values())
            if not vals:
                continue
            jit = np.linspace(-0.07, 0.07, len(vals))
            scatter_shadow(ax, x + jit, vals, s=16,
                           color=RATIO_COL[x], alpha=0.95 if isb else 0.5,
                           linewidths=0.4, edgecolors="white")
        med = [(x, float(np.median(list(per[lab].values()))))
               for lab, x, _ in lv if per.get(lab)]
        if med:
            plot_shadow(ax, [m[0] for m in med], [m[1] for m in med], color=C_INK,
                        lw=1.5, marker="D", ms=4.2, mec="white", mew=0.7)
        ax.axvline(0, color=C_GRAY, ls="--", lw=1.0, alpha=0.75, zorder=1)
        for lab, x, _ in lv:            # 大误差与训练诊断标注
            c = conf.get(lab)
            if not c or not per.get(lab):
                continue
            nc, nl = int(c.get("n_crash") or 0), int(c.get("n_lock0") or 0)
            nu = int(c.get("n_unstable") or 0)
            hi, lo = max(per[lab].values()), min(per[lab].values())
            if nc:
                ax.annotate(f"{nc} crash", (x, hi * 1.10), ha="center",
                            fontsize=FS - 4, color=C_RED, fontweight="bold")
            if nl:
                ax.annotate(f"{nl} lock@ep0", (x, lo * 0.70), ha="center",
                            fontsize=FS - 4, color=C_ORANGE, fontweight="bold")
            if nu:
                ntot = int(c.get("n_seeds") or 10)
                ax.annotate(f"{nu}/{ntot} $>10\\times$", (x, hi),
                            xytext=(-5, 5), textcoords="offset points",
                            ha="right", va="bottom", fontsize=FS - 2,
                            color=C_RED, fontweight="bold")
        ax.set_yscale("log")
        ax.set_title(title, loc="left", pad=6)
        ax.set_xticks([-2, -1, 0, 1])
        ax.set_xticklabels([SENS_XLAB[k] for k in (-2, -1, 0, 1)])
        tidy(ax)
    axes[0].set_ylabel("cross-horizon mean error (km, log)")
    fig.text(0.5, 0.006, "scanned value (relative to the default $\\times1$)",
             ha="center", fontsize=FS)
    p = OUT / "fig8_sensitivity.pdf"
    fig.savefig(p)
    fig.savefig(OUT / "fig8_sensitivity.eps", transparent=True)
    fig.savefig(OUT / "fig8_sensitivity.png", dpi=200)
    plt.close(fig)
    return p


def fig_sens_horizon():
    """逐档（10 horizon）细粒度补充：三列（每参数一列），列内 4 档几何的
    跨种子均值误差曲线（log y），默认档加粗并画 ±1 sd 带；配色按档位比值
    跨列统一，便于横向比较『哪个档位在哪一段 horizon 上偏离』。"""
    _, conf, summ = _sens_load()
    if not summ or not conf:
        print("[sens] 缺 sens_summary.csv，跳过 fig9")
        return None
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), sharey=True)
    x = np.arange(len(HORIZONS))
    for ax, (param, title) in zip(axes, SENS_PANELS):
        for lab, xp, isb in _sens_levels(param):
            if not any((lab, h) in summ for h in HORIZONS):
                continue
            mu = np.array([float(summ[(lab, h)]["mean_km"]) for h in HORIZONS])
            sd = np.array([float(summ[(lab, h)]["sd_km"] or 0) for h in HORIZONS])
            plot_shadow(ax, x, mu, color=RATIO_COL[xp],
                        lw=LW_EMP if isb else LW, alpha=1.0 if isb else ALPHA,
                        ls="-" if isb else "--", marker="o",
                        ms=4.6 if isb else 3.6, mec="white", mew=0.8,
                        label="default" if isb else SENS_XLAB[int(xp)])
            if isb:
                ax.fill_between(x, np.maximum(mu - sd, 1e-2), mu + sd,
                                color=RATIO_COL[xp], alpha=0.13, lw=0, zorder=1)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(HLAB, fontsize=FS - 2)
        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel("prediction horizon (h)", fontsize=FS - 1)
        tidy(ax)
    axes[0].set_ylabel("model mean error (km, log)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4,
               fontsize=FS - 3, frameon=False)
    p = OUT / "fig9_sens_horizon.pdf"
    fig.savefig(p)
    fig.savefig(OUT / "fig9_sens_horizon.eps", transparent=True)
    fig.savefig(OUT / "fig9_sens_horizon.png", dpi=200)
    plt.close(fig)
    return p


# ── 模型装载（供本脚本与 dorma_figs.py 复用）────────────────────────
def _load_net_model(run: Path):
    """载入 run 的 ckpt，返回 (model, R)。w0 与结构超参一律从该 run 的
    config.json 读取——硬编码会让 κ_w=3w0 偏 3%，长窗 rollout 被指数放大
    （600 s 级角速率误差×720h=数十弧度）。模型装载同时供 dorma_figs.py 的
    端点/RTN/ECDF 计算复用，避免两处超参口径漂移。"""
    import json
    import sys
    import torch
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import run_elift_scdml as R  # noqa: E402

    cfg = json.loads((run / "config.json").read_text())
    w0 = float(cfg["w0"])
    # 早期 run 的 config 缺新增键、或显式存为 JSON null（如 hid_p=0 的臂
    # lam_floor=null），一律用 `or 默认值` 容错——cfg.get(k, d) 遇到 None
    # 仍返回 None，会直接让 float(None) 崩掉。
    model = R.ELiftSCDML("cpu", w0, act=cfg.get("activation") or "gelu",
                         d=int(cfg.get("d") or 32), hid_p=int(cfg.get("hid_p") or 0),
                         hid_r=float(cfg.get("hid_r") or 0.064),
                         lam_floor=float(cfg.get("lam_floor") or 1e-3),
                         lam_init=float(cfg.get("lam_init") or 3e-3),
                         hid_init_std=float(cfg.get("hid_init_std") or 1e-2),
                         hid_couple=bool(cfg.get("hid_couple", True)),
                         coef_mode=cfg.get("coef_mode", "frozen"),
                         h0_mode=cfg.get("h0_mode") or "const",
                         ctrl_mode=cfg.get("ctrl_mode") or "off",
                         ctrl_r=float(cfg.get("ctrl_r") or 0.128),
                         t_ref=float(cfg.get("t_ref") or 0.0),
                         t_span=float(cfg.get("t_span") or 1.0))
    R._load_state(model, torch.load(run / "ckpt.pt", map_location="cpu",
                                   weights_only=False), "cpu")
    for m_ in model.mods:
        m_.eval()
    return model, R




def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all",
                    choices=["all", "metrics", "sensitivity"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    apply_dorma_style()          # DORMA 视觉语言（rcParams 全局生效）
    if args.only in ("all", "metrics"):
        m, arms = collect()
        got = [x for x in (fig_curves(m, arms),
                           fig_matrix_radar(m, arms)) if x]
        for g in got:
            print(f"写出 {g}")
    if args.only in ("all", "sensitivity"):
        got = [x for x in (fig_sens_scatter(), fig_sens_horizon()) if x]
        for g in got:
            print(f"写出 {g}")

if __name__ == "__main__":
    main()
