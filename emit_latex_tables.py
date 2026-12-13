"""从结果 CSV 生成论文表格体（paper/tables/*.tex），保证与 CSV 逐位一致。

生成:
  tab_allmethods.tex   主表（均值口径）：H × 7 方法
  tab_median.tex       主表（中位数口径）
  tab_hidden.tex       隐状态三臂消融（H × 3 臂 + 跨种子统计）
  tab_sensitivity.tex  容量单因素敏感性（A_s 的跨次统计与大误差运行计数）
results_macros.tex 另含敏感性小节引用的 \Sens* 宏，全部回溯到 sens_*.csv。
锚点 SGP4 的均值取各方法 CSV 的 baseline_mean_km（同一批测试窗口），
中位数由数据集 + 每种子切分直接复算（与 run_elift_scdml.py 逐位一致）。

用法: python emit_latex_tables.py
"""
from __future__ import annotations

import paths

import csv
import sys
from pathlib import Path

import numpy as np

RES = paths.RESULTS_DIR
OUT = paths.PKG_ROOT / "tables"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
HOR = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]
SEEDS = list(range(667, 677))
METHODS = [("C25-Spc", "results_10seeds.csv"), ("C25-Gen", "results_gen_10seeds.csv"),
           ("OrbitNet", "results_orbitnet_10seeds.csv"),
           ("NODE-RBF", "results_node_10seeds.csv"),
           ("iTransformer", "results_itransformer_10seeds.csv")]
ARMS = [("off", "无隐通道"), ("const", "隐状态+常数 $h_0$"),
        ("net", "隐状态+逐样本 $h_0$")]
# 注：ctrl（形式 B 时变控制输入）与 netctrl 联合臂已从论文方法与实验部分移除，
# 其 CSV 与 run 目录仅作归档证据保留（理由见 project_memory.md 的经验教训）。
# 顿号分隔符：这些宏在正文里被放进数学模式（如 $\HALiKLoseAnchor\,$h），
# 数学字体无 U+3001，直接写顿号会缺字并可能被读成连写数字，故包一层 \text{}。
SEP = r"\text{、}"


def load(p: Path) -> dict:
    if not p.exists():
        return {}
    d: dict = {}
    for r in csv.DictReader(p.open()):
        d.setdefault(int(r["seed"]), {})[float(r["t"])] = r
    return d


def mean_over(d: dict, col: str):
    seeds = [s for s in d if len(d[s]) == 10]
    if not seeds:
        return None, 0
    M = np.array([[float(d[s][h][col]) for h in HOR] for s in seeds])
    return M.mean(axis=0), len(seeds)


def base_median():
    """锚点中位数：按每种子 50/50 切分复算（与训练脚本逐位一致）。"""
    from scdml_data import load_dataset  # noqa: E402
    df = load_dataset()
    r0 = df[["X_base_real", "Y_base_real", "Z_base_real"]].to_numpy() / 1000.0
    tgt = df[["X_predict_real", "Y_predict_real", "Z_predict_real"]].to_numpy() / 1000.0
    sg = df[["X_predict_sgdp4", "Y_predict_sgdp4", "Z_predict_sgdp4"]].to_numpy() / 1000.0
    tg = df["time_pred_group"].to_numpy()
    n = len(df)
    acc = []
    for s in SEEDS:
        te = np.random.RandomState(s).permutation(n)[n // 2:]
        e = np.linalg.norm(tgt[te] - sg[te], axis=1)
        acc.append([float(np.median(e[tg[te] == h])) for h in HOR])
    return np.array(acc).mean(axis=0)


def fmt(v, bold=False, nd=1):
    s = f"{v:.{nd}f}" if v >= 1 else f"{v:.2f}"
    return r"\textbf{" + s + "}" if bold else s


def wrap(spec: str, header: str, body: list[str], tabcolsep: float,
         font: str = "footnotesize") -> str:
    """输出完整 tabular（不把 \\input 嵌进 tabular —— 会破坏对齐）。"""
    return (f"\\{font}\n"
            f"\\setlength{{\\tabcolsep}}{{{tabcolsep}pt}}\n"
            f"\\begin{{tabular}}{{{spec}}}\n"
            "\\toprule\n"
            f"{header} \\\\\n"
            "\\midrule\n"
            + "\n".join(body) + "\n"
            "\\bottomrule\n"
            "\\end{tabular}\n")


def emit_main() -> None:
    cols, names = [], []
    for nm, f in METHODS:
        mu, ns = mean_over(load(RES / f), "model_mean_km")
        cols.append(mu); names.append(nm)
    net, ns_net = mean_over(load(RES / "results_elift_net_10seeds.csv"), "model_mean_km")
    cols.append(net); names.append("HALiK")
    base, _ = mean_over(load(RES / "results_elift_net_10seeds.csv"),
                        "baseline_mean_km")
    order = ["SGP4"] + names
    allc = [base] + cols
    body = []
    for i, h in enumerate(HOR):
        vals = [c[i] for c in allc if c is not None]
        best = min(vals)
        cells = [f"{h:g}"]
        for c in allc:
            if c is None:
                cells.append("--")
            else:
                cells.append(fmt(c[i], abs(c[i] - best) < 1e-9))
        body.append(" & ".join(cells) + r" \\")
    tot = [c.mean() if c is not None else None for c in allc]
    best = min(v for v in tot if v is not None)
    body.append(r"\midrule")
    body.append(" & ".join(["跨时长平均"] + [("--" if v is None else
                                        fmt(v, abs(v - best) < 1e-9)) for v in tot])
                + r" \\")
    hdr = ("$H$ (h) & SGDP4 & C25-Spc & C25-Gen & OrbitNet-adapt & NODE-RBF "
           "& iTransformer-adapt & HALiK")
    (OUT / "tab_allmethods.tex").write_text(
        wrap("@{}r rrrrrrr@{}", hdr, body, 4.5))
    print("tab_allmethods.tex 列序:", order, " n_each:", ns_net)


def emit_median() -> None:
    bm = base_median()
    cols = [bm]
    for nm, f in METHODS:
        mu, _ = mean_over(load(RES / f), "model_median_km")
        cols.append(mu)
    net, _ = mean_over(load(RES / "results_elift_net_10seeds.csv"), "model_median_km")
    cols.append(net)
    body = []
    for i, h in enumerate(HOR):
        vals = [c[i] for c in cols if c is not None]
        best = min(vals)
        body.append(" & ".join([f"{h:g}"] + [fmt(c[i], abs(c[i] - best) < 1e-9)
                                              for c in cols if c is not None]) + r" \\")
    hdr = ("$H$ (h) & SGDP4 & C25-Spc & C25-Gen & OrbitNet-adapt & NODE-RBF "
           "& iTransformer-adapt & HALiK")
    (OUT / "tab_median.tex").write_text(wrap("@{}r rrrrrrr@{}", hdr, body, 4.5))
    print("tab_median.tex 写出")


def emit_hidden() -> None:
    rows, stats = [], []
    for a, name in ARMS:
        d = load(RES / f"results_elift_{a}_10seeds.csv")
        mu, ns = mean_over(d, "model_mean_km")
        if mu is None:
            continue
        seeds = [s for s in d if len(d[s]) == 10]
        m10 = np.array([np.mean([float(d[s][h]["model_mean_km"]) for h in HOR])
                        for s in seeds])
        rows.append(" & ".join(
            [f"{name}（{ns}）"] + [fmt(v) for v in mu]
            + [fmt(float(m10.mean())), f"{m10.std(ddof=1):.2f}" if ns > 1 else "--"]) + r" \\")
        stats.append((a, ns, float(m10.mean()),
                      float(m10.std(ddof=1)) if ns > 1 else 0.0,
                      float(m10.min()), float(m10.max())))
    hdr = ("配置（$n$） & 0.5 & 1 & 2 & 5 & 10 & 24 & 48 & 120 & 240 & 720 "
           "& 均值 & 跨种子 sd")
    (OUT / "tab_hidden.tex").write_text(
        wrap("@{}l cccccccccc rr@{}", hdr, rows, 3.8))
    print("tab_hidden.tex:")
    for a, ns, mu, sd, lo, hi in stats:
        print(f"  {a:>5} n={ns:<3} mean10={mu:6.2f} sd={sd:5.2f} "
              f"CV={(sd / mu * 100) if ns > 1 else 0:4.0f}% [{lo:.2f},{hi:.2f}]")


# ── 超参数敏感性（数据源 = agg_sensitivity.py 的 sens_*.csv）──────────────
SENS_GROUPS = [("hidden", [("h32", 32), ("h64", 64), ("h256", 256)]),
               ("hid_p", [("p2", 2), ("p4", 4), ("p16", 16)]),
               ("d", [("d8", 8), ("d16", 16), ("d64", 64)])]
SENS_PARAM_TEX = {"hidden": r"$h$", "hid_p": r"$p$", "d": r"$d$"}
SENS_BASE = {"hidden": 128, "hid_p": 8, "d": 32}


def _sens_conf() -> dict:
    p = RES / "sens_configs.csv"
    if not p.exists():
        return {}
    return {r["label"]: r for r in csv.DictReader(p.open())}


def _sens_summary() -> dict:
    p = RES / "sens_summary.csv"
    if not p.exists():
        return {}
    return {(r["label"], float(r["t"])): r for r in csv.DictReader(p.open())}


def _sens_pairs() -> list:
    p = RES / "sens_pairs.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def _sens_level_tex(level: int, base: int) -> str:
    q = level / base
    if abs(q - 0.25) < 1e-9:
        return r"$\times\frac{1}{4}$"
    if abs(q - 0.5) < 1e-9:
        return r"$\times\frac{1}{2}$"
    if abs(q - 1.0) < 1e-9:
        return r"$\times1$"
    return r"$\times2$"


def _sens_paired(rows: list, lab: str) -> tuple[float, int]:
    """十档均值口径的配对对数比 t 与检出 15% 效应所需样本量（与 agg 同式）。"""
    xs, ys = [], []
    for r in rows:
        b, y = r.get("base_mean10_km", ""), r.get(f"{lab}_mean10_km", "")
        if b and y:
            xs.append(float(b)); ys.append(float(y))
    lr = np.log(np.array(ys) / np.array(xs))
    sd = lr.std(ddof=1)
    t = float(lr.mean() / (sd / np.sqrt(len(lr))))
    n = int(np.ceil((1.96 + 0.84) ** 2 * sd ** 2 / np.log(1.15) ** 2)) if sd > 0 else -1
    return t, n


def emit_sensitivity() -> None:
    conf = _sens_conf()
    if not conf:
        print("缺 sens_configs.csv，跳过 tab_sensitivity")
        return
    base_med = float(conf["base"]["mean10_median_km"])
    body = []
    b = conf["base"]
    body.append(" & ".join([
        "默认配置", r"$\times1$",
        f"{float(b['mean10_mean_km']):.1f}",
        f"{base_med:.1f}",
        f"{float(b['mean10_cv_pct']):.1f}", "1.00",
        f"{int(b['n_unstable'])}/{int(b['n_seeds'])}"]) + r" \\")
    for param, levels in SENS_GROUPS:
        body.append(r"\midrule")
        for i, (lab, lv) in enumerate(levels):
            r = conf[lab]
            body.append(" & ".join([
                SENS_PARAM_TEX[param] + f"{{=}}{lv}",
                _sens_level_tex(lv, SENS_BASE[param]),
                f"{float(r['mean10_mean_km']):.1f}",
                f"{float(r['mean10_median_km']):.1f}",
                f"{float(r['mean10_cv_pct']):.1f}",
                f"{float(r['mean10_median_km']) / base_med:.2f}",
                f"{int(r['n_unstable'])}/{int(r['n_seeds'])}"]) + r" \\")
    hdr = r"参数取值 & 水平 & 均值 & 中位数 & CV\% & 中位数比 & 大误差"
    (OUT / "tab_sensitivity.tex").write_text(
        wrap("@{}l rrrrrr@{}", hdr, body, 3.2, font="scriptsize"))
    print("tab_sensitivity.tex 写出")


def _sens_macros() -> dict:
    """敏感性小节正文引用的全部数字（均值/中位数/比值/t/检出样本量）。"""
    conf, summ, rows = _sens_conf(), _sens_summary(), _sens_pairs()
    if not conf or not summ:
        return {}
    base_med = float(conf["base"]["mean10_median_km"])
    base_h_med = {h: float(summ[("base", h)]["median_km"]) for h in HOR}

    def num(lab, col, nd=1):
        return f"{float(conf[lab][col]):.{nd}f}"

    def med_ratio(lab, nd=2):
        return f"{float(conf[lab]['mean10_median_km']) / base_med:.{nd}f}"

    def hr(lab, h, col="median_km", base_col=None):
        v = (float(summ[(lab, h)][col]) / base_h_med[h]
             if base_col is None else float(summ[(lab, h)][col]))
        return f"{v:.2f}"

    m = {
        "SensBaseMean": num("base", "mean10_mean_km"),
        "SensBaseMedian": f"{base_med:.1f}",
        "SensBaseCv": num("base", "mean10_cv_pct"),
    }
    for tag, lab in [("HQuarter", "h32"), ("HHalf", "h64"), ("HDouble", "h256"),
                     ("PQuarter", "p2"), ("PHalf", "p4"), ("PDouble", "p16"),
                     ("DQuarter", "d8"), ("DHalf", "d16"), ("DDouble", "d64")]:
        m[f"Sens{tag}Med"] = num(lab, "mean10_median_km")
        m[f"Sens{tag}Ratio"] = med_ratio(lab)
        m[f"Sens{tag}Cv"] = num(lab, "mean10_cv_pct")
    m.update({
        "SensHDoubleMean": num("h256", "mean10_mean_km"),
        "SensHDoubleUnstable": f"{int(conf['h256']['n_unstable'])}",
        "SensPDoubleMax": num("p16", "mean10_max_km"),
        "SensDDoubleMax": num("d64", "mean10_max_km"),
        "SensHQuarterEarlyRatio": hr("h32", 0.5),
        "SensHQuarterLateRatio": hr("h32", 720.0),
        "SensDQuarterEarlyRatio": hr("d8", 0.5),
        "SensDQuarterLateRatio": hr("d8", 720.0),
        "SensPQuarterEarlyRatio": hr("p2", 0.5),
        "SensPQuarterLateRatio": hr("p2", 720.0),
        "SensPDoubleEarlyRatio": hr("p16", 0.5),
        "SensPDoubleLateRatio": hr("p16", 720.0),
        "SensPDoubleLateMeanRatio": f"{float(summ[('p16', 720.0)]['ratio_vs_base']):.2f}",
        "SensBaseLateMean": f"{float(summ[('base', 720.0)]['mean_km']):.1f}",
    })
    # p=16 在 720 h 的均值被单个种子主导：给出剔除该种子后的水平
    ps = RES / "sens_per_seed.csv"
    if ps.exists():
        vals = [float(r["model_mean_km"]) for r in csv.DictReader(ps.open())
                if r["label"] == "p16" and float(r["t"]) == 720.0]
        if len(vals) > 2:
            vals.remove(max(vals))
            m["SensPDoubleLateExcl"] = f"{np.mean(vals):.1f}"
    # 失稳种子的逐种子比值范围（仅 h256）
    unstable = []
    for r in rows:
        b, y = r.get("base_mean10_km", ""), r.get("h256_mean10_km", "")
        if b and y and float(b) and float(y) / float(b) > 10:
            unstable.append(float(y) / float(b))
    if unstable:
        m["SensHDoubleSeedLo"] = f"{min(unstable):.0f}"
        m["SensHDoubleSeedHi"] = f"{max(unstable):.0f}"
    for tag, lab in [("HQuarter", "h32"), ("HHalf", "h64"), ("HDouble", "h256"),
                     ("PQuarter", "p2"), ("PHalf", "p4"), ("PDouble", "p16"),
                     ("DQuarter", "d8"), ("DHalf", "d16"), ("DDouble", "d64")]:
        t, n = _sens_paired(rows, lab) if rows else (float("nan"), -1)
        m[f"SensT{tag}"] = f"{t:.2f}" if rows else "--"
        m[f"SensN{tag}"] = f"{n}" if rows and n > 0 else "--"
    return m


def emit_macros() -> None:
    """把正文引用的关键数字集中生成为 LaTeX 宏，避免多处手改导致数字漂移。"""
    arm = {}
    for a in ("off", "const", "net"):
        d = load(RES / f"results_elift_{a}_10seeds.csv")
        seeds = [s for s in d if len(d[s]) == 10]
        if not seeds:
            continue
        M = np.array([np.mean([float(d[s][h]["model_mean_km"]) for h in HOR])
                      for s in seeds])
        Hm = np.array([[float(d[s][h]["model_mean_km"]) for h in HOR] for s in seeds])
        arm[a] = dict(n=len(seeds), m10=M.mean(),
                      sd=M.std(ddof=1) if len(M) > 1 else 0.0, lo=M.min(), hi=M.max(),
                      hor=Hm.mean(axis=0), vals=M)
    net = arm["net"]
    off = arm["off"]
    baselines = {}
    for nm, f in METHODS:
        mu, ns = mean_over(load(RES / f), "model_mean_km")
        baselines[nm] = mu                      # 逐档向量
    runner = min(baselines.items(), key=lambda kv: kv[1].mean())
    gain = (runner[1].mean() - net["m10"]) / runner[1].mean() * 100
    # 配对统计 off vs net（仅用两臂共同的种子）
    def per_seed(a):
        d = load(RES / f"results_elift_{a}_10seeds.csv")
        return {s: float(np.mean([float(d[s][h]["model_mean_km"]) for h in HOR]))
                for s in d if len(d[s]) == 10}
    po, pn = per_seed("off"), per_seed("net")
    ss = sorted(set(po) & set(pn))
    x = np.array([po[s] for s in ss]); y = np.array([pn[s] for s in ss])
    lr = np.log(y / x)
    t = lr.mean() / (lr.std(ddof=1) / np.sqrt(len(lr)))
    a1, a0 = np.polyfit(x, y, 1)
    fv = x.var(ddof=1) / y.var(ddof=1)
    import scipy.stats as st  # noqa: E402
    fvp = st.f.sf(fv, len(x) - 1, len(y) - 1)
    fvp_s = f"{fvp:.0e}"
    mant, expo = fvp_s.split("e")
    fvp_tex = f"{int(mant)}\\times 10^{{{int(expo)}}}"
    base, _ = mean_over(load(RES / "results_elift_net_10seeds.csv"),
                        "baseline_mean_km")
    sg_growth = base[-1] / base[0]
    # 逐档「HALiK 是否最优」核验：把论文中"某档区间取得最优"的断言做实
    allcols = {"SGP4": base}
    for nm, f in METHODS:
        allcols[nm] = baselines[nm]
    allcols["HALiK"] = net["hor"]
    win_idx = [i for i in range(len(HOR))
               if allcols["HALiK"][i] <= min(c[i] for k, c in allcols.items()
                                              if k != "HALiK") + 1e-9]
    best_cnt = len(win_idx)
    best_list = SEP.join(f"{HOR[i]:g}" for i in win_idx)
    tail = [i for i in win_idx if HOR[i] >= 10]
    if tail and tail == list(range(tail[0], tail[-1] + 1)):
        best_tail = f"{HOR[tail[0]]:g}--{HOR[tail[-1]]:g}"
    else:
        best_tail = "--"
    short_best = ([f"{HOR[i]:g}" for i in win_idx if HOR[i] < 10] or ["无"])
    best_tail_cnt = len(tail)
    # HALiK 相对解析锚点（SGP4）失手的档位，用于精确表述"短档不及锚点"
    lose_anchor = [f"{HOR[i]:g}" for i in range(len(HOR))
                   if net["hor"][i] > base[i]]
    lose_anchor_txt = SEP.join(lose_anchor) if lose_anchor else "无"
    # const 臂的补充统计
    cst = arm.get("const")
    pc = per_seed("const")
    ss_c = sorted(set(po) & set(pc))
    m10_c = np.array([pc[s] for s in ss_c])

    # const vs net：h0 口径的单因素干净对照（两臂只差初值是否锚点条件化）
    pconst, pnet = per_seed("const"), per_seed("net")
    ss_cn = sorted(set(pconst) & set(pnet))
    xc = np.array([pconst[s] for s in ss_cn])
    yn = np.array([pnet[s] for s in ss_cn])
    if len(ss_cn) > 1:
        lcn = np.log(yn / xc)
        tcn = float(lcn.mean() / (lcn.std(ddof=1) / np.sqrt(len(lcn))))
        lcn_mean = float(np.exp(lcn.mean()))
    else:
        tcn, lcn_mean = float("nan"), float("nan")
    mac = {
        "HALiKMean": f"{net['m10']:.1f}",
        "HALiKMeanHorizons": f"{net['hor'].min():.1f}--{net['hor'].max():.1f}",
        "HALiKHorizonRatio": f"{net['hor'].max() / net['hor'].min():.1f}",
        "RunnerName": runner[0],
        "RunnerMean": f"{runner[1].mean():.1f}",
        "HALiKGain": f"{gain:.0f}",
        "NTwentyFour": f"{net['hor'][HOR.index(24)]:.1f}",
        "CGenTwentyFour": f"{baselines['C25-Gen'][HOR.index(24)]:.1f}",
        "NTwentyFourGain": f"{(baselines['C25-Gen'][HOR.index(24)] - net['hor'][HOR.index(24)]) / baselines['C25-Gen'][HOR.index(24)] * 100:.0f}",
        "HALiKLong": f"{net['hor'][HOR.index(720)]:.1f}",
        "CGenLong": f"{baselines['C25-Gen'][HOR.index(720)]:.1f}",
        "OffMean": f"{off['m10']:.1f}",
        "OffSd": f"{off['sd']:.1f}",
        "OffCV": f"{off['sd'] / off['m10'] * 100:.0f}",
        "OffRange": f"{off['lo']:.1f}--{off['hi']:.1f}",
        "NetSd": f"{net['sd']:.1f}",
        "NetCV": f"{net['sd'] / net['m10'] * 100:.0f}",
        "NetRange": f"{net['lo']:.1f}--{net['hi']:.1f}",
        "ArmN": f"{net['n']}",
        "FStat": f"{fv:.1f}",
        "FPval": fvp_tex,
        "ShrinkSlope": f"{a1:.3f}",
        "ShrinkIntercept": f"{a0:.1f}",
        "LogRatioPct": f"{np.exp(lr.mean()) * 100 - 100:+.1f}",
        "PairedT": f"{t:.2f}",
        "SGPFourGrowth": f"{sg_growth:.0f}",
        "OffLong": f"{off['hor'][HOR.index(720)]:.1f}",
        "NetLong": f"{net['hor'][HOR.index(720)]:.1f}",
        "ShrinkRatioCorr": f"{np.corrcoef(x, y / x)[0, 1]:.2f}",
        "ShrinkCorr": f"{np.corrcoef(x, y)[0, 1]:.2f}",
        "ConstN": f"{cst['n'] if cst else 0}",
        "ConstMean": f"{cst['m10']:.1f}" if cst else "--",
        "ConstHi": f"{cst['hi']:.1f}" if cst else "--",
        "ConstLo": f"{cst['lo']:.1f}" if cst else "--",
        "ConstHiPct": (f"{(np.max(m10_c) / po[ss_c[int(np.argmax(m10_c))]] - 1) * 100:.0f}"
                       if len(ss_c) else "--"),
        "ConstSpread": f"{cst['hi'] / cst['lo']:.2f}" if cst else "--",
        "HALiKBestCnt": f"{best_cnt}",
        "HALiKBestTail": best_tail,
        "HALiKBestTailCnt": f"{best_tail_cnt}",
        "HALiKBestList": best_list,
        "HALiKBestShort": SEP.join(short_best),
        "HALiKLoseAnchor": lose_anchor_txt,
        "HALiKLoseAnchorCnt": f"{len(lose_anchor)}",
        "OffMin": f"{off['lo']:.1f}",
        "NetMin": f"{net['lo']:.1f}",
        "OffMax": f"{off['hi']:.1f}",
        "NetMax": f"{net['hi']:.1f}",
        "CvsNN": f"{len(ss_cn)}",
        "CvsNConst": f"{xc.mean():.1f}" if len(ss_cn) else "--",
        "CvsNNet": f"{yn.mean():.1f}" if len(ss_cn) else "--",
        "CvsNConstSd": f"{xc.std(ddof=1):.1f}" if len(ss_cn) > 1 else "--",
        "CvsNNetSd": f"{yn.std(ddof=1):.1f}" if len(ss_cn) > 1 else "--",
        "CvsNConstRange": (f"{xc.min():.1f}--{xc.max():.1f}" if len(ss_cn) else "--"),
        "CvsNNetRange": (f"{yn.min():.1f}--{yn.max():.1f}" if len(ss_cn) else "--"),
        "CvsNLogPct": (f"{lcn_mean * 100 - 100:+.1f}" if len(ss_cn) > 1 else "--"),
        "CvsNT": f"{tcn:.2f}" if len(ss_cn) > 1 else "--",
    }
    mac.update(_sens_macros())
    lines = ["% 由 emit_latex_tables.py 自动生成，禁止手改",
             "% 数据源: experiment/results/results_elift_*.csv、六个对比方法 CSV 与 sens_*.csv"]
    for k, v in mac.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (paths.PKG_ROOT / "tables" / "results_macros.tex"
     ).write_text("\n".join(lines) + "\n")
    print("results_macros.tex:", {k: mac[k] for k in
          ("HALiKMean", "RunnerMean", "HALiKGain", "OffSd", "NetSd", "FStat")})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    emit_main()
    emit_median()
    emit_hidden()
    emit_sensitivity()
    emit_macros()
