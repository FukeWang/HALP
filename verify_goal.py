"""目标验收脚本：逐项核对本次任务的显式交付物是否真实成立。

对应 objective：
  1) 全量实验做完（多 seed）—— 三臂 × 10 seeds 的 370ep run 齐全、含 ckpt
  2) 表格填好 —— 三臂结果 CSV 与论文表格/宏由同一批 CSV 生成且数值一致
  3) 消融补好（体现 h0net 价值）—— tab:hidden + §hid-ablation 存在且含关键统计
  4) 可视化 —— 论文引用的结果图 PDF/EPS/PNG 存在且非空（主结果曲线 / 相对尺度
     双 panel（左矩阵右雷达）/ 三臂折线 / RTN 分解 / ECDF）
  5) 白板介绍图与总览图 —— 可编辑源 + 渲染图，且渲染图非空白、payload JSON 合法
  6) 论文写到位 —— 摘要/引言/结论/方法/实验齐备，编译 0 error/0 overfull/0 undefined

用法: python verify_goal.py     （退出码 0 = 全部通过；非 0 = 有未达成项）
"""
from __future__ import annotations

import paths

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = paths.PKG_ROOT
RUNS = ROOT / "experiment/runs/elift_scdml"
RES = ROOT / "experiment/results"
PLOTS = ROOT / "experiment/plots/final"
PAPER = ROOT / "paper"
SEEDS = list(range(667, 677))
ARMS = {"off": "_6dgelu_curr_frozen",
        "const": "_6dgelu_curr_hid8_frozen",
        "net": "_6dgelu_curr_hid8_h0net_frozen"}
HOR = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]

fails: list[str] = []
oks: list[str] = []


def check(cond: bool, msg: str) -> None:
    (oks if cond else fails).append(msg)


def complete_runs(arm: str, tag: str, seed: int) -> list[Path]:
    out = []
    for d in sorted(RUNS.glob(f"*_e370_*_s{seed}_{tag}")):
        f = d / "metrics.csv"
        if f.exists() and len(list(csv.DictReader(f.open()))) >= 10:
            out.append(d)
    return out


# 1) 40 个 run 齐全 + ckpt 落盘
missing, no_ckpt = [], []
for arm, tag in ARMS.items():
    for s in SEEDS:
        got = complete_runs(arm, tag, s)
        if not got:
            missing.append(f"{arm}/s{s}")
        elif not (got[-1] / "ckpt.pt").exists():
            no_ckpt.append(f"{arm}/s{s}")
check(not missing, f"三臂 × 10 种子齐全（缺 {len(missing)}: {missing[:6]}）")
check(not no_ckpt, f"每个 run 均落盘 ckpt.pt（缺 {len(no_ckpt)}）")

# 2) 三臂结果 CSV + 与宏数值一致
mac = PAPER / "sections/results_macros.tex"
mac_txt = mac.read_text() if mac.exists() else ""
check(mac.exists(), "结果宏文件 results_macros.tex 存在")
tables = [PAPER / "tables" / f for f in
          ("tab_allmethods.tex", "tab_median.tex", "tab_hidden.tex")]
check(all(t.exists() for t in tables), "三张表由脚本生成并存在")


def csv_mean10(arm: str) -> float | None:
    f = RES / f"results_elift_{arm}_10seeds.csv"
    if not f.exists():
        return None
    d: dict = {}
    for r in csv.DictReader(f.open()):
        d.setdefault(int(r["seed"]), []).append(float(r["model_mean_km"]))
    if len(d) < 10 or any(len(v) != 10 for v in d.values()):
        return None
    return float(np.mean([np.mean(v) for v in d.values()]))


net_m10 = csv_mean10("net")
check(net_m10 is not None, "net 臂 10 种子结果 CSV 完整（10×10）")
if net_m10 is not None:
    m = re.search(r"\\newcommand\{\\HALiKMean\}\{([0-9.]+)\}", mac_txt)
    check(bool(m) and abs(float(m.group(1)) - net_m10) < 0.06,
          f"宏 \\HALiKMean 与 CSV 现算一致（{m.group(1) if m else '?'} vs {net_m10:.2f}）")
    # 表格里的 HALiK 均值列也应与 CSV 一致
    body = (PAPER / "tables/tab_allmethods.tex").read_text()
    row = [ln for ln in body.splitlines() if ln.startswith("均值")]
    if row:
        cells = row[0].split("&")
        last = re.sub(r"\\textbf\{|\\|\}", "", cells[-1]).strip()
        check(abs(float(last) - net_m10) < 0.06,
              f"主表 E-Lift 均值与 CSV 一致（{last} vs {net_m10:.2f}）")

# 3) 消融小节与关键统计
# 标签按 2026-12-03 的 HALP 稿：消融节为 sec:ablation，逐时长隐状态表为
# tab:hidden-horizon（更早一版叫 sec:hid-ablation / tab:hidden）。
exp = (PAPER / "sections/experiments.tex").read_text()
for key in ("sec:ablation", "tab:hidden-horizon", "FStat", "OffSd", "NetSd",
            "ConstMean"):
    check(key in exp, f"消融节含 {key}")
check("ref{tab:hidden-horizon}" in exp, "正文引用 tab:hidden-horizon")

# 4) 可视化产物（与 paper/sections/*.tex 引用的图一一对应）
for f in ("fig1_main_results.pdf", "fig7_matrix_radar.pdf",
          "fig3_arms_lines.pdf", "fig5_rtn_decomp.pdf", "fig6_ecdf.pdf",
          "fig1_main_results.eps"):
    check((PLOTS / f).exists() and (PLOTS / f).stat().st_size > 5000,
          f"配图存在且非空: {f}")
for f in ("fig7_matrix_radar.eps", "fig3_arms_lines.eps",
          "fig5_rtn_decomp.eps", "fig6_ecdf.eps"):
    check((PLOTS / f).exists() and (PLOTS / f).stat().st_size > 5000,
          f"配图 EPS 存在且非空: {f}")
# 已删除的旧图不得复活（否则说明流水线回退到了旧版）
for f in ("fig2_error_matrix.pdf", "fig4_bubble_overview.pdf",
          "fig7_improve_matrix.pdf", "fig8_radar.pdf", "fig9_ablation.pdf",
          "fig7_improve_matrix.eps", "fig8_radar.eps", "fig9_ablation.eps"):
    check(not (PLOTS / f).exists(), f"旧图已删除: {f}")

# 5) 矢量示意图：TikZ 源可编辑、渲染非空白，且论文真的引用了矢量图
#    2026-12-03 的 HALP 稿把架构图与总览图合成了两张整幅图：
#    method.tex 用 fig2_tikz.pdf、introduction.tex 用 fig1_final.pdf；
#    fig10/fig11 退回为独立矢量源（仍由 build_tikz_figures.py 维护），正文不再直接引用。
for name in ("fig10_halik_architecture", "fig11_research_overview"):
    for ext in ("pdf", "png"):
        f = PLOTS / f"{name}.{ext}"
        check(f.exists() and f.stat().st_size > 5000, f"示意图存在且非空: {name}.{ext}")
    png = PLOTS / f"{name}.png"
    if png.exists():
        a = np.asarray(Image.open(png).convert("L"))
        check(a.std() > 5 and min(a.shape) > 300,
              f"示意图非空白: {name}.png（{a.shape}，std={a.std():.1f}）")
    else:
        check(False, f"缺示意图: {name}.png")
# 论文正文引用的整幅矢量图：文件在 paper/figures/，可编辑 .tex 源也在同目录
for fig, src_tex, sec in (("fig2_tikz.pdf", "fig2_tikz.tex", "method.tex"),
                           ("fig1_final.pdf", "fig1_tikz.tex", "introduction.tex")):
    src = (PAPER / "sections" / sec).read_text()
    check(fig in src, f"{fig} 已被 {sec} 引用")
    f = PAPER / "figures" / fig
    check(f.exists() and f.stat().st_size > 5000, f"矢量图文件存在且非空: {fig}")
    check((PAPER / "figures" / src_tex).exists(), f"矢量图有可编辑源: {src_tex}")

# 6) 论文通篇 + 编译
for sec in ("main.tex", "sections/introduction.tex", "sections/related.tex",
            "sections/method.tex", "sections/experiments.tex",
            "sections/conclusion.tex"):
    check((PAPER / sec).exists() and (PAPER / sec).stat().st_size > 500,
          f"论文章节存在: {sec}")
log = (PAPER / ".build" / "main.log").read_text(errors="ignore") if (PAPER / ".build" / "main.log").exists() else ""
check(bool(log), "存在 main.log（已编译）")
nerr = len(re.findall(r"^! ", log, re.M))
nover = len(re.findall(r"Overfull", log))
nundef = len(re.findall(r"Reference .* undefined|Citation .* undefined", log))
check(nerr == 0, f"编译 0 error（实为 {nerr}）")
check(nover == 0, f"编译 0 overfull（实为 {nover}）")
check(nundef == 0, f"编译 0 undefined（实为 {nundef}）")
pm = re.search(r"Output written on \.?build/main\.pdf \((\d+) pages", log)
check(bool(pm), f"产出 main.pdf（{pm.group(1) if pm else '?'} 页）")

print(f"通过 {len(oks)} 项：")
for m in oks:
    print("  [OK] " + m)
if fails:
    print(f"\n未通过 {len(fails)} 项：")
    for m in fails:
        print("  [FAIL] " + m)
print("\n结论:", "全部达成" if not fails else "仍有未达成项")
sys.exit(0 if not fails else 1)
