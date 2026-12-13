"""三参数控制变量敏感性扫描的汇总与统计判读（2026-10-17）。

设计: 10 配置（3 参数 × 4 档几何 ¼/½/1×/2×，共享基准 (hidden=128, hid_p=8,
      d=32)）× 10 种子 = 100 run；基准 30 run 复用既有 370ep 主表 run。
判重口径与 run_sensitivity.py 完全一致（直接 import 其 find_complete），保证
表/图数据与驱动器口径不漂移。

产出（全部落 <pkg>/results/）:
  sens_per_seed.csv   逐 run 逐档长表（config 三元组 + label + seed + 10 档指标）
  sens_summary.csv    配置 × 档 跨种子统计（mean/sd/cv/median/min/max/spread）
                      + 该档相对基准的比值 → 逐档 10-horizon 补充图数据源
                      （ratio_med_vs_base 为逐样本中位数口径）
  sens_configs.csv    配置级十档均值跨种子统计 + 相对基准比值 + 失稳标记
                      → 三列散点+中位线图数据源
                      （med10_median_km / med10_ratio_vs_base 为逐样本中位数口径；
                       n_unstable = 逐 seed 十档均值超过基准同口径中位数
                       UNSTABLE_X 倍的种子数）
  sens_pairs.csv      逐 seed 的配置效应（mean10 / med10 与相对基准的逐 seed 比值）
  sens_stats.txt      配对检验（均值与中位数两套口径）+ 失稳/崩溃诊断 + 风险披露
  sens_missing.txt    未完成项清单（用于进度核对）

失稳/崩溃信号（从 log.txt 解析，均由 run_elift_scdml.py 落盘）:
  crash    : "non-finite loss @ ..."（fail-fast），或 metrics.csv 缺失
  lock0    : 末级（全档）best_ep=0 —— 项目已记录的学习率不衰减失败模式
  max|pred|: 最后一个有限 epoch 的位置预测最大模长（km），发散前兆指标

用法: python agg_sensitivity.py [--require-complete]
"""
from __future__ import annotations

import paths

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from run_sensitivity import BASE, LEVELS, RUNS, SEEDS, find_complete, label_of

OUT = paths.RESULTS_DIR
HORIZONS = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]
COLS = ["t", "n", "base_mean_km", "model_mean_km", "model_median_km",
        "model_rmse_km", "model_vel_rmse_kms", "improvement_pct"]
BASE_KEY = (BASE["hidden"], BASE["hid_p"], BASE["d"])
# 失稳判据：逐 seed 十档均值 > UNSTABLE_X × 基准配置同口径跨种子中位数。
# 取 10 倍使判据只捕捉真正的灾难性离群（本批仅 h256 的 3 个种子触发），
# 避免 d64 的 260.7 km 之类接近边界者随阈值微小变动而翻转。
UNSTABLE_X = 10.0

RE_CRASH = re.compile(r"non-finite loss @")
RE_FINAL_BEP = re.compile(r"\[seed \d+\] best_ep=(-?\d+)")
RE_MAXPRED = re.compile(r"max\|pred\|=([0-9.]+)km")
RE_EP = re.compile(r"^\s+ep\s*(\d+)/(\d+) \[", re.M)
RE_STAGE_END = re.compile(r"\] 结束: best_ep=(-?\d+) train_mae=([0-9.]+)")


def enumerate_configs() -> dict[tuple, dict]:
    """10 个配置的 (hidden, hid_p, d) → 元信息（含 base 标记与图用 label）。"""
    out: dict[tuple, dict] = {}
    for param, levels in LEVELS.items():
        for lv in levels:
            c = dict(BASE)
            c[param] = lv
            key = (c["hidden"], c["hid_p"], c["d"])
            base = key == BASE_KEY
            out.setdefault(key, {
                "hidden": key[0], "hid_p": key[1], "d": key[2],
                "param": None if base else param,
                "level": None if base else lv,
                "label": "base" if base else label_of(param, lv),
                "base": base,
            })
    return out


def parse_log(run: Path) -> dict:
    """从 log.txt 提取失稳/崩溃诊断信号；缺失或异常一律降级为 unknown。"""
    f = run / "log.txt"
    d = {"crash": False, "final_best_ep": None, "max_pred_km": None,
         "ep_done": None, "ep_total": None, "stage_end": 0}
    if not f.exists():
        return d
    txt = f.read_text(errors="ignore")
    d["crash"] = bool(RE_CRASH.search(txt))
    m = RE_FINAL_BEP.findall(txt)
    if m:
        d["final_best_ep"] = int(m[-1])
    mp = RE_MAXPRED.findall(txt)
    if mp:
        d["max_pred_km"] = float(mp[-1])
    ep = RE_EP.findall(txt)
    if ep:
        d["ep_done"], d["ep_total"] = int(ep[-1][0]), int(ep[-1][1])
    d["stage_end"] = len(RE_STAGE_END.findall(txt))
    return d


def collect():
    """→ data[(hidden,hid_p,d)][seed] = (rows, run_name, diag)；missing 清单。"""
    data, missing = {}, []
    for key in enumerate_configs():
        per = {}
        for s in SEEDS:
            want = dict(BASE, seed=s, hidden=key[0], hid_p=key[1], d=key[2])
            hit = find_complete(want)
            diag = {"crash": True, "final_best_ep": None, "max_pred_km": None,
                    "ep_done": None, "ep_total": None, "stage_end": 0}
            if hit is None:
                missing.append((key, s))
                continue
            with (hit / "metrics.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            if len(rows) < len(HORIZONS):
                missing.append((key, s))
                continue
            diag = parse_log(hit)
            per[s] = (rows, hit.name, diag)
        data[key] = per
    return data, missing


def vec(rows, col):
    return np.array([float(r[col]) for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true",
                    help="有任一 (配置,种子) 未完成即非零退出（用于队列门控）")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    metas = enumerate_configs()
    data, missing = collect()

    if missing:
        lines = ["未完成 (hidden,hid_p,d) seed"] + [
            f"{k} s{s}" for k, s in missing]
        (OUT / "sens_missing.txt").write_text("\n".join(lines) + "\n")
        print(f"[进度] 未完成 {len(missing)} 项，已完成 "
              f"{sum(len(v) for v in data.values())}/{len(metas) * len(SEEDS)}"
              f"；清单见 sens_missing.txt")
    elif (OUT / "sens_missing.txt").exists():
        (OUT / "sens_missing.txt").unlink()
    if args.require_complete and missing:
        raise SystemExit(2)

    # 1) 逐 run 逐档长表
    with (OUT / "sens_per_seed.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "hidden", "hid_p", "d", "seed", "run"] + COLS)
        for key, m in metas.items():
            for s, (rows, rname, _) in sorted(data[key].items()):
                for r in rows:
                    w.writerow([m["label"], key[0], key[1], key[2], s, rname]
                               + [r.get(c, "") for c in COLS])

    # 2) 配置 × 档 跨种子统计（含该档相对基准比值）
    base_v = {h: np.array([vec(data[BASE_KEY][s][0], "model_mean_km")[i]
                           for s in data[BASE_KEY]]) .mean()
              for i, h in enumerate(HORIZONS)} if data[BASE_KEY] else {}
    # 中位数口径：逐档先对测试样本取中位数（model_median_km），再跨种子取中位数
    base_med_h = {h: float(np.median([vec(data[BASE_KEY][s][0], "model_median_km")[i]
                                      for s in data[BASE_KEY]]))
                  for i, h in enumerate(HORIZONS)} if data[BASE_KEY] else {}

    with (OUT / "sens_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "param", "level", "base", "t", "n_seeds",
                    "mean_km", "sd_km", "cv_pct", "median_km", "min_km",
                    "max_km", "spread_x", "vel_rmse_kms_mean",
                    "ratio_vs_base", "med_km", "ratio_med_vs_base"])
        for key, m in metas.items():
            ss = sorted(data[key])
            if not ss:
                continue
            for i, h in enumerate(HORIZONS):
                v = np.array([vec(data[key][s][0], "model_mean_km")[i] for s in ss])
                vm = np.array([vec(data[key][s][0], "model_median_km")[i] for s in ss])
                vv = np.array([vec(data[key][s][0], "model_vel_rmse_kms")[i] for s in ss])
                r = v.mean() / base_v[h] if h in base_v and base_v[h] else ""
                rm = (np.median(vm) / base_med_h[h]
                      if h in base_med_h and base_med_h[h] else "")
                w.writerow([m["label"], m["param"] or "base", m["level"] or "",
                            int(m["base"]), h, len(v),
                            f"{v.mean():.3f}",
                            f"{v.std(ddof=1):.3f}" if len(v) > 1 else "",
                            f"{v.std(ddof=1) / v.mean() * 100:.1f}" if len(v) > 1 else "",
                            f"{np.median(v):.3f}", f"{v.min():.3f}", f"{v.max():.3f}",
                            f"{v.max() / v.min():.2f}" if v.min() > 0 else "",
                            f"{vv.mean():.5f}",
                            f"{r:.3f}" if r != "" else "",
                            f"{np.median(vm):.3f}",
                            f"{rm:.3f}" if rm != "" else ""])

    # 3) 配置级（十档均值 / 十档中位数）跨种子统计 + 失稳汇合
    mean10 = {key: {s: vec(data[key][s][0], "model_mean_km").mean()
                    for s in data[key]} for key in metas}
    med10 = {key: {s: vec(data[key][s][0], "model_median_km").mean()
                   for s in data[key]} for key in metas}
    base_mean10_med = (float(np.median(list(mean10[BASE_KEY].values())))
                       if mean10[BASE_KEY] else 0.0)
    base_med10_med = (float(np.median(list(med10[BASE_KEY].values())))
                      if med10[BASE_KEY] else 0.0)
    with (OUT / "sens_configs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "param", "level", "base", "n_seeds",
                    "mean10_mean_km", "mean10_sd_km", "mean10_cv_pct",
                    "mean10_median_km", "mean10_min_km", "mean10_max_km",
                    "med10_median_km", "med10_ratio_vs_base", "n_unstable",
                    "spread_x", "n_crash", "n_lock0", "max_pred_km_max",
                    "ep_done_min", "ep_total", "stages_min"])
        for key, m in metas.items():
            ss = sorted(mean10[key])
            if not ss:
                continue
            v = np.array([mean10[key][s] for s in ss])
            vm10 = np.array([med10[key][s] for s in ss])
            dgs = [data[key][s][2] for s in ss]
            n_crash = sum(bool(g["crash"]) for g in dgs)
            n_lock0 = sum(g["final_best_ep"] == 0 for g in dgs)
            n_unstable = (sum(float(mean10[key][s]) > UNSTABLE_X * base_mean10_med
                              for s in ss) if base_mean10_med else 0)
            mx = [g["max_pred_km"] for g in dgs if g["max_pred_km"] is not None]
            epd = [g["ep_done"] for g in dgs if g["ep_done"] is not None]
            ept = [g["ep_total"] for g in dgs if g["ep_total"] is not None]
            stg = [g["stage_end"] for g in dgs]
            w.writerow([m["label"], m["param"] or "base", m["level"] or "",
                        int(m["base"]), len(v), f"{v.mean():.3f}",
                        f"{v.std(ddof=1):.3f}" if len(v) > 1 else "",
                        f"{v.std(ddof=1) / v.mean() * 100:.1f}" if len(v) > 1 else "",
                        f"{np.median(v):.3f}", f"{v.min():.3f}", f"{v.max():.3f}",
                        f"{np.median(vm10):.3f}",
                        (f"{np.median(vm10) / base_med10_med:.3f}"
                         if base_med10_med else ""),
                        n_unstable,
                        f"{v.max() / v.min():.2f}" if v.min() > 0 else "",
                        n_crash, n_lock0,
                        f"{max(mx):.1f}" if mx else "",
                        min(epd) if epd else "", max(ept) if ept else "",
                        min(stg) if stg else ""])

    # 4) 逐 seed 配置效应（相对基准；均值与中位数两套口径）
    with (OUT / "sens_pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed"] + [f"{m['label']}_mean10_km" for m in metas.values()]
                   + [f"{m['label']}_med10_km" for m in metas.values()]
                   + [f"{m['label']}_ratio" for m in metas.values()]
                   + [f"{m['label']}_med10_ratio" for m in metas.values()])
        for s in SEEDS:
            row = [s]
            for key in metas:
                row.append(f"{mean10[key][s]:.3f}" if s in mean10[key] else "")
            for key in metas:
                row.append(f"{med10[key][s]:.3f}" if s in med10[key] else "")
            for key in metas:
                if s in mean10[key] and s in mean10[BASE_KEY]:
                    row.append(f"{mean10[key][s] / mean10[BASE_KEY][s]:.3f}")
                else:
                    row.append("")
            for key in metas:
                if s in med10[key] and s in med10[BASE_KEY]:
                    row.append(f"{med10[key][s] / med10[BASE_KEY][s]:.3f}")
                else:
                    row.append("")
            w.writerow(row)

    # 5) 统计判读
    lines = []
    p = lines.append

    def paired(key, src=None):
        src = mean10 if src is None else src
        ss = [s for s in SEEDS if s in src[key] and s in src[BASE_KEY]]
        if len(ss) < 2:
            return None
        x = np.array([src[BASE_KEY][s] for s in ss])
        y = np.array([src[key][s] for s in ss])
        lr = np.log(y / x)
        return dict(n=len(ss), ratios=y / x, logmean=float(np.exp(lr.mean())),
                    logsd=float(lr.std(ddof=1)),
                    t=float(lr.mean() / (lr.std(ddof=1) / np.sqrt(len(lr)))),
                    n_detect=int(np.ceil((1.96 + 0.84) ** 2 * lr.std(ddof=1) ** 2
                                         / np.log(1.15) ** 2)) if lr.std(ddof=1) > 0 else -1)

    p("=" * 92)
    p("三参数控制变量敏感性扫描（OFAT，基准 = hidden128 / hid_p8 / d32，370ep 同预算）")
    p("=" * 92)
    p(f"{'label':>6} {'param':>7} {'level':>5} | {'mean10 mean':>11} "
      f"{'sd':>7} {'CV%':>5} {'median':>8} {'min':>7} {'max':>7} {'spread':>6} "
      f"| {'med10':>8} {'ratio':>6} {'unst':>4} | {'crash':>5} {'lock0':>5}")
    for key, m in metas.items():
        ss = sorted(mean10[key])
        if not ss:
            p(f"{m['label']:>6} {'-':>7} {'-':>5} | 未完成")
            continue
        v = np.array([mean10[key][s] for s in ss])
        vm = np.array([med10[key][s] for s in ss])
        dgs = [data[key][s][2] for s in ss]
        n_unst = (sum(float(mean10[key][s]) > UNSTABLE_X * base_mean10_med
                      for s in ss) if base_mean10_med else 0)
        p(f"{m['label']:>6} {str(m['param'] or 'base'):>7} "
          f"{str(m['level'] if m['level'] is not None else '-'):>5} | "
          f"{v.mean():11.2f} {v.std(ddof=1):7.2f} "
          f"{v.std(ddof=1) / v.mean() * 100:5.1f} {np.median(v):8.2f} "
          f"{v.min():7.2f} {v.max():7.2f} {v.max() / v.min():6.2f} | "
          f"{np.median(vm):8.2f} "
          f"{np.median(vm) / base_med10_med if base_med10_med else 0:6.2f} "
          f"{n_unst:4d} | "
          f"{sum(bool(g['crash']) for g in dgs):5d} "
          f"{sum(g['final_best_ep'] == 0 for g in dgs):5d}")
    p("")
    p("=" * 92)
    p("相对基准的配对效应（逐 seed 十档均值的对数比，配对 t；n 小仅供量级参考）")
    p("=" * 92)
    for key, m in metas.items():
        if m["base"]:
            continue
        st = paired(key)
        if not st:
            p(f"{m['label']}: 可用配对不足")
            continue
        p(f"{m['label']:>6} ({m['param']}={m['level']}): n={st['n']} "
          f"几何均值比={st['logmean']:.3f} ({st['logmean'] * 100 - 100:+.1f}%) "
          f"log-sd={st['logsd']:.3f} 配对t={st['t']:.2f} "
          f"｜检出15%效应需n≈{st['n_detect']}")
        p(f"       逐 seed 比={np.round(st['ratios'], 3)}")
        p(f"       注意: 基准自身 3 个扫描维度共用同一组 run，本表的"
          f"『基准』为控制变量基准，非独立重复。")
    p("")
    p("=" * 92)
    p("相对基准的配对效应（中位数口径：逐样本中位数 → 十档均值 → 跨种子；同上格式）")
    p("=" * 92)
    for key, m in metas.items():
        if m["base"]:
            continue
        st = paired(key, med10)
        if not st:
            p(f"{m['label']}: 可用配对不足")
            continue
        p(f"{m['label']:>6} ({m['param']}={m['level']}): n={st['n']} "
          f"几何均值比={st['logmean']:.3f} ({st['logmean'] * 100 - 100:+.1f}%) "
          f"log-sd={st['logsd']:.3f} 配对t={st['t']:.2f} "
          f"｜检出15%效应需n≈{st['n_detect']}")
        p(f"       逐 seed 比={np.round(st['ratios'], 3)}")
    p("")
    p("=" * 92)
    p("失稳/崩溃诊断（逐配置，诊断源 = log.txt）")
    p("=" * 92)
    any_issue = False
    for key, m in metas.items():
        dgs = [(s, data[key][s][2]) for s in sorted(data[key])]
        crash = [s for s, g in dgs if g["crash"]]
        lock0 = [s for s, g in dgs if g["final_best_ep"] == 0]
        inc = [(s, g["ep_done"], g["ep_total"], g["stage_end"]) for s, g in dgs
               if (g["stage_end"] < 10 or g["ep_done"] is None
                   or g["ep_total"] is None or g["ep_done"] < g["ep_total"])]
        n_unst = (sum(float(mean10[key][s]) > UNSTABLE_X * base_mean10_med
                      for s in sorted(data[key])) if base_mean10_med else 0)
        if crash or lock0 or inc or n_unst:
            any_issue = True
            p(f"{m['label']:>6}: crash={crash or '-'} lock0={lock0 or '-'} "
              f"unstable={n_unst} "
              f"未完成={[f's{s}(ep{a}/{b},stage{c})' for s, a, b, c in inc] or '-'}")
    if not any_issue:
        p("无失稳/崩溃信号（全部配置全部种子均正常收敛、跑满预算、无 lock0）。")
    p("")
    p("=" * 92)
    p("风险披露")
    p("=" * 92)
    p("(a) 控制变量（OFAT）设计：每次仅动一个旋钮，不考察参数间交互；"
      "论文描述须为『单参数敏感性』而非全因子敏感性。")
    p("(b) d 不是纯容量旋钮：β_b=R_TOTAL/(d·H_b) 使算子逐样本增益上界随 d 反比缩放，"
      "故 d 扫描同时改了容量与传播增益的标定口径；")
    p("   hid_p / hidden 无此耦合。三参数的可比性须在论文中分别表述。")
    p("(c) --hidden 扫的是『全部 MLP 共用宽度』（enc/gnet/dec 与 B/C/S/α/h0 网络），"
      "非仅参数生成网络容量。")
    p("(d) 种子 667/669 为超参定型种子、670-673 原取自 57ep 批，与评测重叠，"
      "存在选择偏置（与主表同一批种子，便于配对）。")
    p("(e) 多配置比较未做多重比较校正；逐 seed 配对 n=10 的检出功效有限，"
      "小效应（<15%）不足以判定显著性。")
    p("(f) 基准 run 由三个扫描维度共用，故三列散点图中的『1×』点重合于同一组 "
      "10 个 run。")
    (OUT / "sens_stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n写出: sens_per_seed.csv / sens_summary.csv / sens_configs.csv / "
          f"sens_pairs.csv / sens_stats.txt / sens_missing.txt → {OUT}")


if __name__ == "__main__":
    main()
