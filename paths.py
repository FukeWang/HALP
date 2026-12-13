"""集中路径配置。所有脚本通过本模块解析数据、结果与输出目录，
不依赖原作者机器上的绝对路径。

默认按包内相对布局解析：
    <pkg>/code/          本目录
    <pkg>/data/scd_ml_data/   SCD-ML 原始数据（4 个无扩展名 CSV）
    <pkg>/runs/          训练输出
    <pkg>/results/       聚合结果

可用环境变量覆盖：
    HALP_DATA_DIR   数据目录
    HALP_RUNS_DIR   训练输出目录
    HALP_RESULTS_DIR  聚合结果目录
"""
from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("HALP_DATA_DIR", PKG_ROOT / "data" / "scd_ml_data"))
RUNS_DIR = Path(os.environ.get("HALP_RUNS_DIR", PKG_ROOT / "runs"))
RESULTS_DIR = Path(os.environ.get("HALP_RESULTS_DIR", PKG_ROOT / "results"))

for _d in (RUNS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
