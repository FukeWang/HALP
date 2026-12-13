"""参数敏感性扫描驱动器：三参数控制变量扫描（2026-10-17）。

设计（与论文主表严格同口径，仅动被扫的单个旋钮）:
  扫描维度 × 档位（4 档几何 ¼/½/1×/2×；1× = 主配置，直接复用既有主表 run）
    --hidden  MLP 宽度     ∈ {32, 64, 128*, 256}      *=128 主配置
    --hid-p   隐状态维数 p ∈ {2, 4, 8*, 16}           *=8   主配置
    --d-lift  提升维数 d   ∈ {8, 16, 32*, 64}         *=32  主配置
  非基准档 = 3 参数 × 3 档 × 10 种子 = 90 run；基准 30 run 复用既有主表 run。

统一预算（与既有 370ep 主表逐项一致，不可改动）:
  --epochs 370 --final-epochs 100 --curriculum --batch 32 --lr 3e-4
  --final-lr 3e-5 --coef-mode frozen --h0-mode net --device cuda

判重口径：不靠目录名 tag 猜测，而是读每个 run 的 config.json 逐字段比对
（20 项），命中且 metrics.csv ≥ 10 行才视为已有完整结果 → SKIP。这样可避免
s671 那类"同 tag 但 epoch/lr 不同"的异配置目录被误判为已完成。

用法:
  python run_sensitivity.py --dry-run     # 只打印队列，不训练
  python run_sensitivity.py               # 后台起队列，CONC=12
"""
from __future__ import annotations

import sys

import paths

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = paths.PKG_ROOT
RUNS = ROOT / "experiment/runs/elift_scdml"
LOGD = ROOT / "experiment/logs/sensitivity"
PY = sys.executable
SCRIPT = ROOT / "repro_calderon2025/run_elift_scdml.py"
SEEDS = list(range(667, 677))
CONC = 12

BASE = dict(hidden=128, hid_p=8, d=32)          # 主配置（1× 档）
LEVELS = {                                       # 4 档几何（¼/½/1×/2×）
    "hidden": [32, 64, 128, 256],
    "hid_p":  [2, 4, 8, 16],
    "d":      [8, 16, 32, 64],
}
FLAG = {"hidden": "--hidden", "hid_p": "--hid-p", "d": "--d-lift"}


def label_of(param: str | None, level: int) -> str:
    """配置的图/表短标签（base 由调用方单独处理）。"""
    if param is None:
        return "base"
    return {"hidden": "h", "hid_p": "p", "d": "d"}[param] + str(level)

COMMON = ["--epochs", "370", "--final-epochs", "100", "--curriculum",
          "--batch", "32", "--lr", "3e-4", "--final-lr", "3e-5",
          "--coef-mode", "frozen", "--h0-mode", "net", "--device", "cuda"]


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return a is not None and abs(float(a) - b) < tol


def cfg_matches(cfg: dict, want: dict) -> bool:
    """逐字段核对 config.json 是否就是目标配置（含对旧 run 缺失键的默认值）。"""
    if cfg.get("seed") != want["seed"]:
        return False
    if cfg.get("epochs") != 370 or cfg.get("batch") != 32:
        return False
    if not close(cfg.get("lr"), 3e-4) or not close(cfg.get("final_lr"), 3e-5):
        return False
    if cfg.get("d") != want["d"]:
        return False
    if cfg.get("hidden", 128) != want["hidden"]:   # 旧 run 无该键 → 默认 128
        return False
    if cfg.get("hid_p") != want["hid_p"]:
        return False
    if (cfg.get("supervision") != "6d" or cfg.get("steps") != 720
            or cfg.get("activation") != "gelu" or cfg.get("n") != 35999):
        return False
    if cfg.get("coef_mode") != "frozen":
        return False
    if cfg.get("sched") != "cosine":
        return False
    if cfg.get("curriculum") is not True:
        return False
    if cfg.get("stage_epochs") != 30 or cfg.get("final_epochs") != 100:
        return False
    if cfg.get("resume") not in (None, ""):
        return False
    if cfg.get("ctrl_mode", "off") != "off":       # 旧 run 无该键 → 默认 off
        return False
    if want["hid_p"] > 0:                          # 隐状态通道开启口径
        if cfg.get("h0_mode") != "net" or cfg.get("hid_couple") is not True:
            return False
        if not close(cfg.get("hid_r"), 0.064, 1e-9):
            return False
        if not close(cfg.get("lam_floor"), 1e-3, 1e-12):
            return False
    else:                                          # p=0 退化口径
        if cfg.get("h0_mode") is not None or cfg.get("hid_couple") is not None:
            return False
    return True


def find_complete(want: dict):
    """扫全部 run 目录，返回第一个 config 逐字段吻合且 metrics 完整者。"""
    for d in sorted(RUNS.iterdir()):
        cj, mc = d / "config.json", d / "metrics.csv"
        if not d.is_dir() or not cj.exists() or not mc.exists():
            continue
        try:
            cfg = json.loads(cj.read_text())
        except Exception:
            continue
        if not cfg_matches(cfg, want):
            continue
        try:
            rows = sum(1 for _ in mc.open()) - 1
        except Exception:
            continue
        if rows >= 10:
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只打印队列不训练")
    ap.add_argument("--conc", type=int, default=CONC)
    args = ap.parse_args()

    LOGD.mkdir(parents=True, exist_ok=True)
    queue = []
    for param, levels in LEVELS.items():
        for lv in levels:
            if lv == BASE[param]:
                continue                            # 基准档复用既有主表 run
            for s in SEEDS:
                queue.append((param, lv, s))

    qlog = None if args.dry_run else (LOGD / "_queue.log").open("a")

    def note(msg: str) -> None:
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True)
        if qlog:
            qlog.write(line + "\n")
            qlog.flush()

    # 队列预检：把已有完整结果的项标出，便于 dry-run 核对
    todo, skip = [], []
    for param, lv, s in queue:
        want = dict(BASE, seed=s)
        want[param] = lv
        (skip if find_complete(want) else todo).append((param, lv, s))

    note(f"队列 n={len(queue)} 待跑={len(todo)} 已有={len(skip)} conc={args.conc}")
    for param, lv, s in skip:
        note(f"SKIP {param}={lv} s{s} (已有完整结果)")
    if args.dry_run:
        for param, lv, s in todo:
            print(f"  TODO {param}={lv} s{s}  →  "
                  f"{' '.join(COMMON)} {FLAG[param]} {lv}")
        print(f"dry-run: 待跑 {len(todo)}，已有 {len(skip)}")
        return

    active: list[tuple[subprocess.Popen, str]] = []
    while todo or active:
        while todo and len(active) < args.conc:
            param, lv, s = todo.pop(0)
            want = dict(BASE, seed=s)
            want[param] = lv
            hit = find_complete(want)               # 二次确认（并发期间可能落盘）
            if hit:
                note(f"SKIP {param}={lv} s{s} (已有完整结果)")
                continue
            cmd = [PY, "-u", str(SCRIPT), "--seeds", str(s), *COMMON,
                   "--hidden", str(want["hidden"]),
                   "--hid-p", str(want["hid_p"]),
                   "--d-lift", str(want["d"])]
            logp = LOGD / f"{param}_{lv}_s{s}.log"
            with logp.open("w") as fh:
                p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     cwd=str(SCRIPT.parent))
            active.append((p, f"{param}={lv} s{s}"))
            note(f"START {param}={lv} s{s} pid={p.pid} log={logp.name}")
        time.sleep(30)
        keep = []
        for p, desc in active:
            rc = p.poll()
            if rc is None:
                keep.append((p, desc))
            else:
                note(f"{'DONE' if rc == 0 else 'FAIL'} {desc} rc={rc}")
        active = keep

    note("队列全部结束")
    if qlog:
        qlog.close()


if __name__ == "__main__":
    main()
