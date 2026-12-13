"""各方法预测时序图：位置/速度 6 变量分开画，每方法×每档抽 10 个测试窗口，
每窗口一张独立 PDF。

协议事实（图内如实标注）：
- SCD-ML 为样本级协议：真值只有 t0/t1 两个端点（位置+速度），无中间时刻真值；
- 端到端方法（E-Lift 720 步分块递推、NODE 720 步 RK4）有完整模型 rollout 时序；
- 残差修正方法（C25-Gen/C25-Spc/OrbitNet/iTransformer）与解析锚点 SGDP4
  只产生 t1 端点预测，图中以端点呈现。

模型权重：E-Lift 用主结果 seed 667 canonical run 的 ckpt；其余五方法由
train_for_plots.py 在同一协议下重训（run_gen/run_repro/run_baselines 未存权重）。
画图窗口固定 rng 抽取（同档跨方法共用同一批窗口，保证横向可比）。

输出: experiment/plots/rollouts/{method}/H{H}h_w{k}_row{row}.pdf（700 张）
"""
from __future__ import annotations

import paths

import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

for _p in (str(pathlib.Path(__file__).resolve().parent),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scdml_data import TIMES, NON_SEQ_COLS, load_dataset, load_sequence  # noqa: E402
from model import GRUResidualNet  # noqa: E402
from run_baselines_scdml import OrbitNetRes, ITResCfg, _norm_by_train  # noqa: E402
from iTransformer import Model as ITransformerModel  # noqa: E402
from node import VectorField, _rk4_rollout  # noqa: E402
import run_elift_scdml as R  # noqa: E402  (ELiftSCDML/_load_state/常量)

SEED = 667
PLOT_RNG = 20261014
N_WIN = 10
STEPS = R.STEPS                     # 720
OUTROOT = paths.PKG_ROOT / "plots" / "rollouts"
CKROOT = paths.RUNS_DIR / "plots_seed667"
ELIFT_RUN = paths.RUNS_DIR / ("
                 "20261015-163823_elift-scdml_d32_e370_lr0.0003_s667__6dgelu_curr_frozen")

C_MODEL = {"E-Lift": "#1f77b4", "NODE": "#17becf"}      # 蓝 / 青
C_EP = "#d62728"                                        # 端点预测 红
C_GT = "black"


def set_ax(ax, title, xlab=False):
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title(title, fontsize=10)
    if xlab:
        ax.set_xlabel("time since $t_0$ (h)", fontsize=9)
    ax.tick_params(labelsize=8)


def plot_window(method, H, row, tgrid, gt0, gt1, curves, endpoints, note, out):
    """curves: {label: (color, (T,6))}; endpoints: {label: (color, (6,))}."""
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2), sharex=True)
    names = ["$x$ (km)", "$y$ (km)", "$z$ (km)",
             "$v_x$ (km/s)", "$v_y$ (km/s)", "$v_z$ (km/s)"]
    for j in range(6):
        ax = axes[j // 3, j % 3]
        for lab, (c, arr) in curves.items():
            ax.plot(tgrid, arr[:, j], color=c, lw=1.8, label=lab, zorder=3)
        for lab, (c, pt) in endpoints.items():
            ax.plot([H], [pt[j]], "o", color=c, ms=6, label=lab, zorder=4)
        ax.plot([0, H], [gt0[j], gt1[j]], "o", color=C_GT, ms=6, zorder=5,
                label="ground truth (t0/t1)")
        set_ax(ax, names[j], xlab=(j >= 3))
    axes[0, 0].legend(fontsize=7, loc="best", framealpha=0.85)
    fig.suptitle(f"{method}   $H$={H:g} h   test window row={row} (seed {SEED} split)",
                 fontsize=11)
    fig.text(0.5, 0.005, note, ha="center", fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out, format="pdf")
    plt.close(fig)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_dataset()
    seq_all = load_sequence("svmmj")
    n = len(df)
    n_seq_feat = seq_all.shape[2]
    non_all = df[NON_SEQ_COLS].to_numpy(dtype=np.float32)
    y_all = df[["error_X_predict", "error_Y_predict", "error_Z_predict"]].to_numpy(dtype=np.float32)
    tg = df["time_pred_group"].to_numpy()
    # 真值（米 → km, km/s）；t0 速度来自 base_real，t1 速度来自 predict_real（数据集含速度真值）
    gt_all = np.concatenate([
        df[["X_base_real", "Y_base_real", "Z_base_real"]].to_numpy() / 1000.0,
        df[["dX_base_real", "dY_base_real", "dZ_base_real"]].to_numpy() / 1000.0,
        df[["X_predict_real", "Y_predict_real", "Z_predict_real"]].to_numpy() / 1000.0,
        df[["dX_predict_real", "dY_predict_real", "dZ_predict_real"]].to_numpy() / 1000.0,
    ], axis=1)                                    # (N,12): t0 pos3 vel3, t1 pos3 vel3
    sgd_all = np.concatenate([
        df[["X_base_real", "Y_base_real", "Z_base_real"]].to_numpy() / 1000.0,
        df[["dX_base_real", "dY_base_real", "dZ_base_real"]].to_numpy() / 1000.0,
        df[["X_predict_sgdp4", "Y_predict_sgdp4", "Z_predict_sgdp4"]].to_numpy() / 1000.0,
        df[["dX_predict_sgdp4", "dY_predict_sgdp4", "dZ_predict_sgdp4"]].to_numpy() / 1000.0,
    ], axis=1)                                    # SGDP4: t0=锚点真值, t1=传播列
    z0_all = df[["X_base_real", "Y_base_real", "Z_base_real",
                 "dX_base_real", "dY_base_real", "dZ_base_real"]].to_numpy(dtype=np.float32)
    z1_all = df[["X_predict_real", "Y_predict_real", "Z_predict_real"]].to_numpy(dtype=np.float32)
    dt_all = (df["unixTime_predict"] - df["unixTime_base"]).to_numpy(dtype=np.float64)

    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(n)
    tr, te = perm[:n // 2], perm[n // 2:]

    # 每档抽 10 个测试窗口（同档跨方法共用）
    prng = np.random.RandomState(PLOT_RNG)
    wins = {}
    for t in TIMES:
        cand = te[tg[te] == t]
        wins[t] = np.sort(prng.choice(cand, N_WIN, replace=False))

    # ---------------- 归一化统计量 ---------------- #
    sq_n, _, _ = _norm_by_train(seq_all, tr)
    non_n, _, _ = _norm_by_train(non_all, tr)
    y_n, med_y, iqr_y = _norm_by_train(y_all, tr)
    z0_n, med_z0, iqr_z0 = _norm_by_train(z0_all, tr)
    z1_n, med_z1, iqr_z1 = _norm_by_train(z1_all, tr)

    note_e2e = ("rollout: model trajectory (720 steps); SCD-ML is a sample-level protocol - "
                "ground truth exists only at t0/t1 endpoints")
    note_ep = ("residual correction / analytic propagation: endpoint prediction only "
               "(no model intermediate trajectory; ground truth only at t0/t1)")

    # ---------------- SGDP4（无模型，端点） ---------------- #
    outdir = OUTROOT / "SGDP4"; outdir.mkdir(parents=True, exist_ok=True)
    for t in TIMES:
        H = t
        for k, row in enumerate(wins[t]):
            plot_window("SGDP4", H, int(row), np.array([0.0, H]),
                        gt_all[row, :6], gt_all[row, 6:], {},
                        {"SGDP4": (C_EP, sgd_all[row, 6:])}, note_ep,
                        outdir / f"H{H:g}h_w{k:02d}_row{row}.pdf")
    print("SGDP4 done", flush=True)

    # ---------------- C25-Gen / C25-Spc / OrbitNet / iTransformer（残差端点） ---------------- #
    for name, fn in [("C25-Gen", "c25gen"), ("C25-Spc", "c25spc"),
                     ("OrbitNet", "orbitnet"), ("iTransformer", "itransformer")]:
        outdir = OUTROOT / name; outdir.mkdir(parents=True, exist_ok=True)
        for t in TIMES:
            H = t
            m_te = tg[te] == t
            rows_t = wins[t]
            if fn == "c25gen":
                ck = torch.load(CKROOT / "c25gen.pt", map_location="cpu", weights_only=False)
                e_pred = None   # 下面统一批预测
                sq_te_t = torch.tensor(np.ascontiguousarray(sq_n[te], dtype=np.float32)).to(device)
                non_te_t = torch.from_numpy(non_n[te].astype(np.float32)).to(device)
                e_norm = np.empty((len(te), 3), dtype=np.float64)
                for ax in range(3):
                    model = GRUResidualNet(n_seq_feat=n_seq_feat).to(device)
                    model.load_state_dict(ck[f"ax{ax}"])
                    model.eval()
                    with torch.no_grad():
                        ps = [model(sq_te_t[i:i + 4096], non_te_t[i:i + 4096]).cpu().numpy()
                              for i in range(0, len(te), 4096)]
                    e_norm[:, ax] = np.vstack(ps)[:, 0]
                e_phys = (e_norm * ck["iqr_y"] + ck["med_y"]) / 1000.0   # y 统计量为米制 → km
                for k, row in enumerate(rows_t):
                    idx = np.where(te == row)[0][0]
                    corr = sgd_all[row, 6:9] + e_phys[idx]
                    # 残差法仅修正位置；t1 速度 = SGDP4 速度（无速度残差）
                    pt = np.concatenate([corr, sgd_all[row, 9:12]])
                    plot_window(name, H, int(row), np.array([0.0, H]),
                                gt_all[row, :6], gt_all[row, 6:], {},
                                {name: (C_EP, pt)}, note_ep,
                                outdir / f"H{H:g}h_w{k:02d}_row{row}.pdf")
            elif fn == "c25spc":
                ck_all = torch.load(CKROOT / "c25spc.pt", map_location="cpu", weights_only=False)
                ck = ck_all[str(t)]
                itr_idx = tr[tg[tr] == t]
                med_s, iqr_s = ck["med_s"], ck["iqr_s"]
                sq_te_n = ((seq_all[rows_t].reshape(-1, n_seq_feat) - med_s) / iqr_s
                           ).reshape(len(rows_t), 10, n_seq_feat)
                med_n = np.median(non_all[itr_idx], 0)
                iqr_n = np.subtract(*np.percentile(non_all[itr_idx], [75, 25], axis=0))
                iqr_n[iqr_n == 0] = 1.0
                non_te_n = (non_all[rows_t] - med_n) / iqr_n
                sq_t = torch.from_numpy(np.ascontiguousarray(sq_te_n, dtype=np.float32)).to(device)
                non_t = torch.from_numpy(non_te_n.astype(np.float32)).to(device)
                e_norm = np.empty((len(rows_t), 3), dtype=np.float64)
                for ax in range(3):
                    model = GRUResidualNet(n_seq_feat=n_seq_feat).to(device)
                    model.load_state_dict(ck[f"ax{ax}"])
                    model.eval()
                    with torch.no_grad():
                        e_norm[:, ax] = model(sq_t, non_t).cpu().numpy()[:, 0]
                e_phys = (e_norm * ck["iqr_y"] + ck["med_y"]) / 1000.0   # y 统计量为米制 → km
                for k, row in enumerate(rows_t):
                    corr = sgd_all[row, 6:9] + e_phys[k]
                    pt = np.concatenate([corr, sgd_all[row, 9:12]])
                    plot_window(name, H, int(row), np.array([0.0, H]),
                                gt_all[row, :6], gt_all[row, 6:], {},
                                {name: (C_EP, pt)}, note_ep,
                                outdir / f"H{H:g}h_w{k:02d}_row{row}.pdf")
            else:
                ck = torch.load(CKROOT / f"{fn}.pt", map_location="cpu", weights_only=False)
                if fn == "orbitnet":
                    model = OrbitNetRes().to(device)
                    model.load_state_dict(ck["sd"]); model.eval()
                    rows_idx = np.array([np.where(te == r)[0][0] for r in rows_t])
                    with torch.no_grad():
                        e_norm = model(torch.tensor(np.ascontiguousarray(sq_n[rows_idx], dtype=np.float32), device=device),
                                       torch.tensor(non_n[rows_idx].astype(np.float32), device=device),
                                       torch.tensor(z0_n[rows_idx, :3].astype(np.float32), device=device)
                                       ).cpu().numpy()
                else:
                    model = ITransformerModel(ITResCfg()).to(device)
                    model.load_state_dict(ck["sd"]); model.eval()
                    rows_idx = np.array([np.where(te == r)[0][0] for r in rows_t])
                    x_te = torch.cat([torch.tensor(np.ascontiguousarray(sq_n[rows_idx], dtype=np.float32), device=device),
                                      torch.zeros(len(rows_idx), 10, 3, device=device)], dim=2)
                    mk_te = torch.tensor(non_n[rows_idx].astype(np.float32), device=device
                                         ).unsqueeze(1).expand(-1, 10, -1)
                    with torch.no_grad():
                        e_norm = model(x_te, mk_te, None, None)[:, 0, 15:18].cpu().numpy()
                e_phys = (e_norm * ck["iqr_y"] + ck["med_y"]) / 1000.0   # y 统计量为米制 → km
                for k, row in enumerate(rows_t):
                    corr = sgd_all[row, 6:9] + e_phys[k]
                    pt = np.concatenate([corr, sgd_all[row, 9:12]])
                    plot_window(name, H, int(row), np.array([0.0, H]),
                                gt_all[row, :6], gt_all[row, 6:], {},
                                {name: (C_EP, pt)}, note_ep,
                                outdir / f"H{H:g}h_w{k:02d}_row{row}.pdf")
            print(f"{name} H={t}h done", flush=True)

    # ---------------- NODE（端到端 rollout） ---------------- #
    outdir = OUTROOT / "NODE"; outdir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(CKROOT / "node.pt", map_location="cpu", weights_only=False)
    for t in TIMES:
        H = t
        rows_t = wins[t]
        sd = ck[str(t)]["sd"]
        for k, row in enumerate(rows_t):
            model = VectorField(6, 128).to(device)
            model.load_state_dict(sd); model.eval()
            z0n = torch.tensor(z0_n[row][None, :].astype(np.float32), device=device)
            with torch.no_grad():
                traj_n = _rk4_rollout(model, z0n, STEPS)[0].cpu().numpy()   # (720,6)
            tau = np.arange(1, STEPS + 1) * (H / STEPS)
            tgrid = np.concatenate([[0.0], tau])
            # 归一化空间 → 物理单位（位置用 z1 统计量=评测口径，速度用 z0 统计量），m、m/s → km、km/s
            traj_km = np.concatenate([
                traj_n[:, :3] * iqr_z1 + med_z1,
                traj_n[:, 3:] * iqr_z0[3:] + med_z0[3:],
            ], axis=1) / 1000.0
            start = gt_all[row, :6]                            # t0 = 真值锚点
            curves = {"NODE": (C_MODEL["NODE"], np.vstack([start, traj_km]))}
            plot_window("NODE", H, int(row), tgrid,
                        gt_all[row, :6], gt_all[row, 6:], curves, {}, note_e2e,
                        outdir / f"H{H:g}h_w{k:02d}_row{row}.pdf")
        print(f"NODE H={t}h done", flush=True)

    # ---------------- E-Lift（端到端 rollout） ---------------- #
    outdir = OUTROOT / "E-Lift"; outdir.mkdir(parents=True, exist_ok=True)
    # E-Lift 的状态空间为 km / km/s（与 run_elift_scdml.py 一致），z0_all 为米制 → /1000
    z0 = np.concatenate([z0_all[:, :3], z0_all[:, 3:]], axis=1).astype(np.float64) / 1000.0
    med = np.median(z0[tr], 0)
    iqr = np.subtract(*np.percentile(z0[tr], [75, 25], axis=0))
    iqr[iqr == 0] = 1.0
    w0 = float(np.median(np.linalg.norm(np.cross(z0[tr, :3], z0[tr, 3:]), axis=1)
                         / np.linalg.norm(z0[tr, :3], axis=1) ** 2))
    # ELIFT_RUN 为未启用隐状态增广、窗口系数锚点生成后冻结的 canonical run：
    # 其 ckpt 无 hid_* 段（故须 pin hid_p=0 与 coef_mode="frozen"），下方 rollout
    # 亦按同一冻结语义复现该模型（Φ=expm(M·Δ) 一次算好再 720 步 bmm）；
    # 二者须成对，勿单独改动。
    model = R.ELiftSCDML(device, w0=w0, act="gelu", hid_p=0, coef_mode="frozen")
    R._load_state(model, torch.load(ELIFT_RUN / "ckpt.pt", map_location="cpu", weights_only=False), device)
    for t in TIMES:
        H = t
        rows_t = wins[t]
        for k, row in enumerate(rows_t):
            delta_s = np.array([dt_all[row] / STEPS], dtype=np.float32)
            z0n = torch.tensor(((z0[row] - med) / iqr).astype(np.float32)[None, :], device=device)
            dlt = torch.tensor(delta_s, device=device)
            B, d = 1, R.D_LIFT
            with torch.no_grad():
                phi = model.enc(z0n)
                Rm = model.gnet(z0n).view(B, d, d)
                beta_b = R.R_TOTAL / (d * STEPS * dlt.clamp(min=1.0))
                sym = beta_b.view(B, 1, 1) * torch.tanh(0.5 * (Rm + Rm.transpose(1, 2)))
                skew = model.skew_cap * torch.tanh(0.5 * (Rm - Rm.transpose(1, 2)))
                Phi = torch.linalg.matrix_exp((sym + skew) * dlt.view(B, 1, 1))
                phis = [phi]
                for _ in range(STEPS):
                    phi = torch.bmm(Phi, phi.unsqueeze(-1)).squeeze(-1)
                    phis.append(phi)
                traj_n = model.dec(torch.stack(phis, dim=1))[0].cpu().numpy()   # (721,6)
            traj_km = traj_n * iqr + med                                        # 单一统计量空间
            tau = np.arange(0, STEPS + 1) * (H / STEPS)
            curves = {"E-Lift": (C_MODEL["E-Lift"], traj_km)}
            plot_window("E-Lift", H, int(row), tau,
                        gt_all[row, :6], gt_all[row, 6:], curves, {}, note_e2e,
                        outdir / f"H{H:g}h_w{k:02d}_row{row}.pdf")
        print(f"E-Lift H={t}h done", flush=True)

    total = sum(1 for _ in OUTROOT.rglob("*.pdf"))
    print(f"\n全部完成: {total} 张 PDF @ {OUTROOT}")


if __name__ == "__main__":
    main()
