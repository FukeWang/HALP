"""SCD-ML 数据加载与校验（Calderón et al. 2025, ESWA 281:127453 复现）。

文件来源: Zenodo record 12804622 (SCD-ML)，已下载至 third_party/scd_ml_data/（无扩展名，实为 CSV）。

关键约定（从原 R 代码逆向确认）:
- sgdp4_celestial_data 即 R 脚本里的 dataset.txt: 35,999 行 × 57 列（米制）。
- sequential_data_smj / _svmmj: 无表头。第 1 行是经 R make.names 破坏的首条数据
  （"X.72009911988.2461" ← "-72009911988.2461"，"X352106462.238043" ← "352106462.238043"），
  可无损还原。还原后共 35,999 行，与 sgdp4_celestial_data 逐行对齐。
- 序列列布局为时间优先: [t1: 体1(xyz) 体2(xyz) ...; t2: ...; ...; t10: ...]，
  smj = 太阳/月球/木星 (90 列 = 10×9)，svmmj = 太阳/金星/月球/火星/木星 (150 列 = 10×15)。
  R 侧 tf$reshape(n,10,n_col) 恰好依赖此布局。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import paths
DATA_DIR = paths.DATA_DIR

TIMES = [0.5, 1, 2, 5, 10, 24, 48, 120, 240, 720]

NON_SEQ_COLS = [
    "unixTime_base",
    "X_base_real", "Y_base_real", "Z_base_real",
    "dX_base_real", "dY_base_real", "dZ_base_real",
    "unixTime_predict",
    "mov_X_sgdp4", "mov_Y_sgdp4", "mov_Z_sgdp4",
]


def _unmake_names(names: list[str]) -> np.ndarray:
    """还原 R write.table 把无表头数值首行变成列名时的破坏（逆 make.names）。

    规则实测: "-a.b" → "X.a.b"（负号→"X."），"a.b" → "Xa.b"（数字开头→"X"前缀）。
    """
    out = []
    for nm in names:
        assert nm.startswith("X"), f"意外的列名 {nm!r}（应为 X 前缀的破坏数值名）"
        rest = nm[1:]
        if rest.startswith("."):
            out.append("-" + rest[1:])
        else:
            out.append(rest)
    return np.array(out, dtype=np.float64)


def load_dataset() -> pd.DataFrame:
    """sgdp4_celestial_data → dataset.txt 等价物，附带 mov_/error_ 派生列。"""
    df = pd.read_csv(DATA_DIR / "sgdp4_celestial_data")
    for ax in "XYZ":
        df[f"mov_{ax}_sgdp4"] = df[f"{ax}_predict_sgdp4"] - df[f"{ax}_base_real"]
        df[f"error_{ax}_predict"] = df[f"{ax}_predict_real"] - df[f"{ax}_predict_sgdp4"]
    return df


def load_sequence(kind: str = "svmmj") -> np.ndarray:
    """读取 sequential_data_{kind}，还原被破坏的首行，返回 (N, 10, F) float32。

    kind="smj" → F=9（太阳/月球/木星），kind="svmmj" → F=15（太阳/金星/月球/火星/木星）。
    """
    path = DATA_DIR / f"sequential_data_{kind}"
    header, body = None, []
    with open(path) as f:
        header = next(f).strip()
        for line in f:
            line = line.strip()
            if line:
                body.append([float(v) for v in line.split(",")])
    names = re.findall(r'"([^"]+)"', header)
    first_row = _unmake_names(names)
    arr_body = np.asarray(body, dtype=np.float64)
    n_t, n_f = 10, {"smj": 9, "svmmj": 15}[kind]
    assert first_row.shape[0] == n_t * n_f, f"{kind}: 首行 {first_row.shape[0]} 列 ≠ 10×{n_f}"
    assert arr_body.shape[1] == n_t * n_f, f"{kind}: 数据 {arr_body.shape[1]} 列 ≠ 10×{n_f}"
    full = np.vstack([first_row, arr_body])  # (35999, 10*F)
    seq = full.reshape(full.shape[0], n_t, n_f).astype(np.float32)
    return seq


def verify_alignment(df: pd.DataFrame, seq: np.ndarray, kind: str = "svmmj") -> dict:
    """对齐校验: 序列第 1 时刻的天体坐标应等于 dataset 中同行 X_<body> 列（基准历元处）。"""
    bodies = {"smj": ["Sun", "Moon", "Jupiter"],
              "svmmj": ["Sun", "Venus", "Moon", "Mars", "Jupiter"]}[kind]
    report = {}
    for bi, body in enumerate(bodies):
        seq_first = seq[:, 0, 3 * bi:3 * bi + 3]          # t1 = base 历元
        ds_cols = df[[f"X_{body}", f"Y_{body}", f"Z_{body}"]].to_numpy()
        err = np.abs(seq_first - ds_cols)
        report[body] = float(err.max())
    return report


def baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    """SGDP4 基线空间误差（km），按 time_pred_group 聚合——用于与论文 Table 对表。"""
    e = df[["error_X_predict", "error_Y_predict", "error_Z_predict"]].to_numpy() / 1000.0
    sp = np.linalg.norm(e, axis=1)
    out = (pd.DataFrame({"t": df["time_pred_group"].to_numpy(), "sp_km": sp})
           .groupby("t")["sp_km"].agg(["mean", "median", "std", "count"]))
    return out.reindex(TIMES)


if __name__ == "__main__":
    df = load_dataset()
    print(f"dataset: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"时间组样本数: {df.groupby('time_pred_group').size().reindex(TIMES).to_dict()}")
    for kind in ["svmmj", "smj"]:
        seq = load_sequence(kind)
        rep = verify_alignment(df, seq, kind)
        ok = all(v < 1.0 for v in rep.values())
        print(f"seq[{kind}]: {seq.shape} 对齐校验(最大偏差, m): "
              + ", ".join(f"{k}={v:.3e}" for k, v in rep.items()) + ("  ✓" if ok else "  ✗ 未对齐!"))
    print("\n=== SGDP4 基线空间误差 (km) —— 对表论文 ===")
    print(baseline_table(df).round(3).to_string())
    print("\n论文锚点: 0.5h = 13.42 km, 720h = 3272.09 km（Calderón et al. 2025, Table）")