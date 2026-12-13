"""E-Lift 在 SCD-ML（Calderón 2025 协议）上的全量运行脚本。

协议预注册（首次运行前锁定，运行后不得调整）：
  - 数据: scdml_data.load_dataset()，35,999 样本，10 档 H，端到端身份
    （输入 = t0 真实锚点状态 + H，输出 = x̂(t1)，非残差修正）。
  - 切分: 每种子随机 50/50（np.random.RandomState(seed).permutation，
    与 run_repro/run_gen 一致）；归一化 = 训练集锚点状态的 median/IQR，
    同一组统计量同时作用于输入锚点与 t1 目标状态（同状态空间）。
  - 模型（对照 baselines/elift.py 参考实现，逐项对应）:
      enc: 6→128→128→d(d=32)；gnet: 6→128→128→d·d（末层 std=1e-4）；
      dec: d→128→128→6。
      M = β_b·tanh(sym) + κ_w·tanh(skew)，β_b = R_TOTAL/(d·H_b) 逐样本，
      H_b = STEPS·Δ_b 为样本窗口跨度（秒）。由 Gershgorin ‖sym_b‖₂ ≤ d·β_b，
      窗口级对称增长上界 STEPS·d·β_b·Δ_b ≡ R_TOTAL，与 H 无关 ⇒ 恒为 e^R_TOTAL。
      R_TOTAL = 0.128（对齐 baselines/elift.py 的窗口级预算 R_SPEC_TOTAL）。
      [修正 2026-10-13] 旧实现取 β = R_TOTAL/(STEPS·d)（与 Δ 无关），在固定 Δ
      的 elift.py 里等价，但此处 Δ = H/720 随档位变化，导致窗口增长上界退化为
      R_TOTAL·H/720（720h 档 e^460.8），长档递推指数爆炸并发散为 NaN；现按
      Δ 归一化后各档窗口增长上界恒定，且与 lr/batch 解耦。
      实现细节：数据集含 385 行零视界退化样本（Δt=0，名义 H=0.5 档），
      β_b 分母对 Δ_b 取下限 1.0s（真实最小 Δ=2.5s）以避免除零，退化样本
      处 M·Δ=0 ⇒ Φ_step=I，等价于恒等传播。
      κ_w = 3·w0，w0 = 训练集锚点 |r×v|/|r|² 的中位数（rad/s）。
      gnet 旋转块偏置以 atanh(w0/κ_w) 初始化（语料中位轨道角速率）。
      Φ = expm(M·Δ_b)，Δ_b = H_b/720（秒），STEPS=720 步分块一阶递推；
      绝不以一次完整窗口矩阵求指数替代。
  - 损失: MSE(归一化预测状态, 归一化 t1 真值状态)（6 维：位置+速度，
      t1 速度真值 = 数据集 d*_predict_real 列）。总损失 = 纯 6 维预测损失。
  - 结构化隐状态模态（2026-10-15，迁移自 DORMA2；--hid-p 0 关闭时为 B=C=0 的
    退化形式）：
      增广状态 ξ=(φ,h)，h∈R^p 单块（不分块，块间结构不做）；
      G = [[M, B], [C, D]]，D = S - Sᵀ - diag(λ)，
      λ = max(softplus(α), λ_floor) 逐分量，S 偏置零。
      系数由四个独立网络（B_θ/C_θ/S_θ/α_θ，参数不共享）生成；M 由 gnet 生成。
      --coef-mode 控制驱动口径：frozen（默认，论文现行语义）=以锚点 z0_norm
      生成一次后整窗冻结（--hid-p 0 时与重构前实现逐位等价）；
      regen=以该步解码状态为条件逐 step 重生成（变体，未进入主结果）。
      传播仍为 Φ=expm(G·Δ) 的 STEPS 步分块一阶递推，解码仍只取 φ 块
      （非整窗一次指数）。
      窗口级增长界：λ_max(sym(GΔ)) ≤ max(d·β_b·Δ, -λ_floor)
      + ½(‖B‖_F + ‖C‖_F)·Δ ≤ (R_TOTAL + HID_R)/STEPS（Weyl + Frobenius 界），
      故 STEPS 步增长上界恒 e^{R_TOTAL + HID_R}，与 H 无关——与 M 的 β_b
      归一化同构，由耦合块封顶 ‖B‖_F, ‖C‖_F ≤ HID_R/(STEPS·Δ) 保证。
      与 DORMA2 原文的三处必要偏离（Δ 变动 + 项目硬约束所致，均已记录）：
        (i) λ_floor 取逐 step 无量纲下界 1e-3，而非原文绝对速率 0.01 s⁻¹：
            本项目 Δ 随档位变化（0.5h 档 2.5s、720h 档 3600s），绝对速率
            0.01 s⁻¹ 在 3600s 档会使隐状态单步衰减到 e^-36 ≈ 0，通道失效。
        (ii) 耦合块按 R_HID/(STEPS·Δ) 范数封顶，而非原文的固定区间 [0.1,2]：
            固定区间不做 Δ 归一化会把窗口增长界退化为 e^{β_hi·H}（720h 档
            发散），与本项目已修复的历史失稳模式同源。
        (iii) 初始隐状态不取原文的 h_0=0（项目硬约束禁止全零初始化）。--h0-mode
            控制口径：net（默认，论文主配置）=输入条件化网络 h_0=H_θ(z_t0)
            （6→h→h→p，末层 std=--hid-init-std），逐样本自由度；const=与样本
            无关的可学习常数参数（小尺度正态 std=1e-2，消融对照）。两种口径
            均为一次前向（开销≈0，与 720 步递推解耦）。
  - [已从论文移除，仅作归档/诊断路径保留] 逐步时变控制输入（--ctrl-mode time，
      形式 B，2026-10-15）：该机制在 370ep 十种子对照下无增益，且与 net 臂在
      长档相互拮抗（netctrl 联合臂均值反而更差），故论文的方法节与实验节均不再
      体现该模块，仅归档经验教训；代码路径与下述描述保留，用于复现已归档的
      ckpt 与聚合 CSV（results_elift_ctrl_10seeds.csv / _netctrl_10seeds.csv）。
      默认 off 为论文主配置，其代码路径与创建 ctrl_net 之前逐位一致。
      逐步时变控制输入的实现语义：
      ξ_{k+1} = Φ_k·ξ_k + Δ·b_θ(t_k)，t_k = t0 + k·Δ（绝对 Unix 秒）。
      b_θ: 1→h→h→(d+p)，只吃时间 τ=(t−t_ref)/t_span ∈≈[0,1]（训练集 t0
      min/max 定标，double 精度换算防 1.6e9 秒级 float32 舍入），输出与 ξ
      同维、注入全状态；物理定位=可学习时变偏置场（ECOM 类经验力补偿的
      结构化对应物，吸收随绝对时间慢变的未建模系统偏差）。
      稳定性：每步范数帽 ‖b_k‖ ≤ ctrl_r/(STEPS·Δ)（Δ 归一，与 β_b/耦合帽
      同构）⇒ 逐步注入 ‖Δ·b_k‖ ≤ ctrl_r/STEPS，窗口总注入 ≤ ctrl_r（与 H
      无关）；末态总偏离 ≤ e^{R_TOTAL+hid_r}·(‖ξ_0‖+ctrl_r)。
      语义边界（如实记录）：数据集跨度 835 天 ≈ 1776 个轨道周期，标量 τ
      的 MLP 受谱偏置限制只能承载天级以上慢变分量；轨道周期级快变分量是
      z0 的函数，已由系数网络（G_θ(z0)）承载，二者正交分解。
      Δ=0 退化样本：Δ·b=0，恒等传播不受影响。off（默认）=关闭，代码路径
      与关闭前逐位一致（ctrl_net 不创建，RNG 流不变）。
  - 预算: Adam + cosine（级内 T_max = 级长），batch 32，300 epochs
    （课程 9×30 + 全档末级 30），梯度范数截断 1.0，按训练集目标 MAE
    保留最优权重（与 R checkpoint monitor="mae" 行为一致）。
    主配置 lr=3e-4、末级独立低 lr=3e-5（--final-lr，防 720h 梯度
    垄断下高 lr 段拽出联合 basin，见论文 sec:elift-cfg）；
    注意脚本默认值 --batch 128 --lr 1e-3 为历史遗留，主配置以
    run config.json（batch 32 / lr 0.0003 / final_lr 3e-5）为准。
  - 课程模式（--curriculum）: 每个 horizon 一个课程级，共 10 级
    （按 H 升序）。stage k 在累积集 {H ≤ H_k} 上训练并从上一级
    最优 ckpt warm-start（防灾难性遗忘，末级 = 全档）；每级
    epochs/10 轮，级内重置 Adam/cosine（T_max = 每级轮数）。
  - 评测: 每档空间误差 e=||real−pred|| (km) 的 mean/median/RMSE，
    同测试行上的 SGDP4 基线一并输出。
  - MLP 宽度（--hidden，默认 HIDDEN=128 = 主配置）: enc(6→h→h→d)、
    gnet(6→h→h→d²)、dec(d→h→h→6) 以及四个隐状态系数网络 B_θ/C_θ/S_θ/α_θ
    与 h0 网络 H_θ 全部共用该宽度。故 --hidden 扫描的是"全部 MLP 宽度"，
    不等价于仅调参数生成网络容量的单旋钮（论文参数敏感性节须如此表述）。
    hidden=128 时模块创建顺序与 RNG 消耗不变，与既有主表 run 逐位等价。

用法:
  python run_elift_scdml.py --seeds 667-676 --epochs 300 --device cuda
"""
from __future__ import annotations

import paths

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from scdml_data import TIMES, load_dataset  # noqa: E402

MU = 398600.4418
R_TOTAL, STEPS, D_LIFT, HIDDEN = 0.128, 720, 32, 128
G_INIT_STD, GRAD_CLIP = 1e-4, 1.0

# ── 结构化隐状态模态（2026-10-15 迁移自 DORMA2 选择性增广通道的"隐状态"）──
# 只迁移隐状态本身：结构化系数 D = S - Sᵀ - diag(λ) 与 λ 下界；不迁移原框架的
# 选择性逐步驱动、VAE 提升、滤波数据接口与高斯闭式传播。E-Lift 的样本级协议
# 没有窗口内观测序列，故选择性语义无处落地，系数改为由四个独立网络以该步解码
# 状态为条件、逐 step 重生成（B_θ: 6→d·p、C_θ: 6→p·d、S_θ: 6→p²、α_θ: 6→p，参数不共享）。
HID_P = 8                            # 隐状态维数 p（单块）
HID_R = 0.064                        # 隐状态耦合的窗口级增长预算（与 R_TOTAL 同口径相加）
HID_LAM_FLOOR, HID_LAM_INIT = 1e-3, 3e-3   # 逐 step 无量纲衰减下界 / λ 初值
HID_LAST_STD, HID_INIT_STD = 1e-2, 1e-2    # 系数网络末层 std / 初始隐状态 std

# ── 逐步时变控制输入（形式 B）──窗口级注入预算与末层 std
CTRL_R, CTRL_LAST_STD = 0.128, 1e-2


class ELiftSCDML:
    def __init__(self, device: str, w0: float, act: str = "gelu",
                 d: int = D_LIFT, hidden: int = HIDDEN, hid_p: int = HID_P,
                 hid_r: float = HID_R, lam_floor: float = HID_LAM_FLOOR,
                 lam_init: float = HID_LAM_INIT, hid_init_std: float = HID_INIT_STD,
                 hid_couple: bool = True, coef_mode: str = "frozen",
                 h0_mode: str = "net", norm_mode: str = "step",
                 ctrl_mode: str = "off", ctrl_r: float = CTRL_R,
                 t_ref: float = 0.0, t_span: float = 1.0,
                 lift_mode: str = "mlp", dec_residual: bool = False):
        import torch.nn as nn
        self.torch, self.device, self.d = torch, device, int(d)
        assert norm_mode in ("step", "fixed"), norm_mode
        # 提升表示口径：mlp=学习式 enc(6→d)/dec(d→6)（主配置）；
        # identity=恒等升维（d=6，enc/dec 均为恒等映射），用于提升表示消融。
        assert lift_mode in ("mlp", "identity"), lift_mode
        if lift_mode == "identity":
            assert int(d) == 6, "lift-mode=identity 要求 --d-lift 6"
        self.lift_mode = lift_mode
        self.dec_residual = bool(dec_residual)
        # 增长预算口径：step=β 与耦合帽按 Δ 归一（主配置，窗口上界与 H 解耦）；
        # fixed=去掉 Δ 归一（β=R/(d·S)、帽=hid_r/S 与 Δ 无关，窗口上界 ∝ H，消融臂）
        self.norm_mode = norm_mode
        self.hidden = int(hidden)
        assert coef_mode in ("regen", "frozen"), coef_mode
        # 系数重生成口径：regen=每步由该步解码状态重生成（论文 eq:extrap 现行语义）；
        # frozen=系数由锚点 z0_norm 生成一次后整窗冻结（历史 E-Lift 语义，
        # 复现 20261014-114303 等主表 run；--hid-p 0 + frozen 与重构前实现逐位等价）。
        self.coef_mode = coef_mode
        assert h0_mode in ("const", "net"), h0_mode
        # 初始隐状态口径：const=可学习常数参数、与样本无关（小尺度正态，禁全零）；
        # net=输入条件化网络 h_0=H_θ(z_t0)（6→h→h→p，末层 std=hid_init_std），
        # 逐样本自由度；两种 coef-mode 下均为一次前向，与 720 步递推解耦（开销≈0）。
        self.h0_mode = h0_mode
        Act = nn.SiLU if act == "silu" else nn.GELU  # swish ≡ SiLU

        hd = self.hidden   # MLP 宽度（默认 HIDDEN=128；--hidden 用于参数敏感性扫描）

        def mlp(inp, out, last_std=None):
            ls = [nn.Linear(inp, hd), Act(), nn.Linear(hd, hd), Act(),
                  nn.Linear(hd, out)]
            if last_std is not None:
                nn.init.normal_(ls[-1].weight, std=last_std)
                nn.init.zeros_(ls[-1].bias)
            return nn.Sequential(*ls)

        d_ = self.d
        if lift_mode == "identity":
            # 恒等提升：无学习式编码/解码，算子直接在归一化六维状态上传播。
            self.enc = nn.Identity()
            self.dec = nn.Identity()
        else:
            self.enc = mlp(6, d_).to(device)
            self.dec = mlp(d_, 6).to(device)
        self.gnet = mlp(6, d_ * d_, last_std=G_INIT_STD).to(device)
        with torch.no_grad():  # 旋转块偏置 = 语料中位轨道角速率
            b = self.gnet[-1].bias
            b.zero_()
            wb = float(np.arctanh(min(w0 / (3 * w0), 0.999)))
            b.view(d_, d_)[0, 1] = wb
            b.view(d_, d_)[1, 0] = -wb
        self.skew_cap = 3.0 * w0

        # ── 结构化隐状态（单块）：四个独立系数网络，分别输出 B/C/S 与 λ 的原始参数 ──
        self.hid_p = int(hid_p)
        self.hid_r, self.hid_couple = float(hid_r), bool(hid_couple)
        self.lam_floor = float(lam_floor)
        self.hid_nets, self.hid_h0, self.hid_net_h0 = [], None, None
        if self.hid_p > 0:
            p = self.hid_p
            if h0_mode == "net":
                # 输入条件化初值 H_θ: 6→h→h→p（末层 std=hid_init_std）。
                # 末层小尺度正态初始化 ⇒ 初值逐样本变化但整体接近零，
                # 既保留"小尺度非零"语义（禁全零死区）又给逐样本自由度。
                self.hid_net_h0 = mlp(6, p, last_std=hid_init_std).to(device)
            else:
                # 初始隐状态：可学习常数参数、与样本无关（小尺度正态，禁全零）
                self.hid_h0 = nn.Parameter(torch.randn(p, device=device)
                                           * hid_init_std)
            # 四个网络参数不共享，均以锚点状态为输入
            self.hid_nets = [
                mlp(6, d_ * p, last_std=HID_LAST_STD).to(device),   # B_θ: 6 → d·p
                mlp(6, p * d_, last_std=HID_LAST_STD).to(device),   # C_θ: 6 → p·d
                mlp(6, p * p, last_std=HID_LAST_STD).to(device),    # S_θ: 6 → p²
                mlp(6, p, last_std=HID_LAST_STD).to(device),        # α_θ: 6 → p（λ 原始标量）
            ]
            with torch.no_grad():  # α 偏置 = softplus^{-1}(lam_init)
                self.hid_nets[3][-1].bias.copy_(torch.full_like(
                    self.hid_nets[3][-1].bias, math.log(math.expm1(lam_init))))

        # ── 逐步时变控制输入（形式 B）：ξ_{k+1}=Φ_k·ξ_k+Δ·b_θ(t_k)，b_θ 只吃绝对时间 ──
        assert ctrl_mode in ("off", "time"), ctrl_mode
        self.ctrl_mode, self.ctrl_r = ctrl_mode, float(ctrl_r)
        self.t_ref, self.t_span = float(t_ref), float(t_span)
        self.ctrl_net = None
        if ctrl_mode == "time":
            # 输出维 = d+hid_p（与 ξ 同维，注入全状态；hid_p=0 时即纯 φ 注入）。
            # 末层 std=CTRL_LAST_STD：初始注入≈小量，优化从小偏差场起步
            self.ctrl_net = mlp(1, d_ + self.hid_p,
                                last_std=CTRL_LAST_STD).to(device)

        self.mods = [self.enc, self.gnet, self.dec] + self.hid_nets \
            + ([self.hid_net_h0] if self.hid_net_h0 is not None else []) \
            + ([self.ctrl_net] if self.ctrl_net is not None else [])
        self.params = [q for m in self.mods for q in m.parameters()] \
            + ([self.hid_h0] if self.hid_h0 is not None else [])

    def _blocks(self, z, delta_s):
        """按传播步装配生成元。z (B,6) 为该步的驱动状态（归一化坐标，系数网络
        唯一输入）；delta_s (B,) 为该步物理步长 Δ（秒）。
        返回：hid_p=0 时 (B,d,d) 的 M；hid_p>0 时 (B,d+p,d+p) 的增广生成元 A。
        β 与耦合封顶均按 Δ 归一（逐 step 预算恒定、与窗口跨度解耦）；
        Δ 上限下限 1.0s 处理零视界退化样本（Δt=0 ⇒ A·Δ=0 ⇒ 指数=恒等）。"""
        T = self.torch
        B, d = z.shape[0], self.d
        R = self.gnet(z).view(B, d, d)
        dc = delta_s.clamp(min=1.0)
        beta_b = R_TOTAL / (d * STEPS * dc) if self.norm_mode == "step" \
            else T.zeros_like(dc) + R_TOTAL / (d * STEPS)
        M = beta_b.view(B, 1, 1) * T.tanh(0.5 * (R + R.transpose(1, 2))) \
            + self.skew_cap * T.tanh(0.5 * (R - R.transpose(1, 2)))
        if self.hid_p == 0:
            return M
        p = self.hid_p
        b_net, c_net, s_net, lam_net = self.hid_nets
        Braw = b_net(z).view(B, d, p)
        Craw = c_net(z).view(B, p, d)
        S = s_net(z).view(B, p, p)
        raw = lam_net(z)                         # λ 原始标量（softplus 稳定式 + 下界）
        sp = T.clamp(raw, min=0.0) + T.log1p(T.exp(-raw.abs()))
        lam = T.clamp(sp, min=self.lam_floor)
        # 耦合块范数封顶：逐样本 ‖B‖_F, ‖C‖_F ≤ HID_R/(S·Δ)（Δ 归一化 ⇒ 逐 step
        # 耦合预算 HID_R/S 与步长无关，保增长上界 e^{R_TOTAL+HID_R}；cap 允许学成零）
        if self.hid_couple:
            cap = (self.hid_r / (STEPS * dc)).view(B, 1, 1) \
                if self.norm_mode == "step" else self.hid_r / STEPS
            Braw = Braw * T.clamp(cap / Braw.flatten(1).norm(dim=1)
                                  .clamp(min=1e-12).view(B, 1, 1), max=1.0)
            Craw = Craw * T.clamp(cap / Craw.flatten(1).norm(dim=1)
                                  .clamp(min=1e-12).view(B, 1, 1), max=1.0)
        else:
            Braw, Craw = Braw * 0.0, Craw * 0.0
        # λ 为逐 step 无量纲衰减率，除 Δ 转为速率 s⁻¹；Δ=0 退化样本处 D·Δ=0 ⇒ Φ=I
        D = (S - S.transpose(1, 2)) - T.diag_embed(lam / dc.view(B, 1))
        return T.cat([T.cat([M, Braw], dim=2), T.cat([Craw, D], dim=2)], dim=1)

    def rollout(self, z0_norm, delta_s, t0_unix=None):
        """单点锚点。z0_norm (B,6) 归一化锚点；delta_s (B,) 传播步长 Δ=H/720（秒）；
        t0_unix (B,) 逐样本绝对 Unix 秒（仅 ctrl_mode="time" 需要，其余口径忽略）。
        窗口从锚点起步 ξ_0=[φ(z_t0); h_0]；h_0 口径由 h0_mode 决定（const=与
        样本无关的可学习常数参数；net=输入条件化 H_θ(z_t0)，逐样本自由度）；
        Φ_k=expm(G_k·Δ) 分块一阶递推 STEPS=720 步，终点解码即预测。

        coef_mode="frozen"（默认，论文现行语义）：系数由锚点 z0_norm 生成一次后
        整窗冻结（G ≡ G_θ(z_t0)，传入 _blocks 的驱动状态为归一化锚点本身），
        只算一个 expm、720 步共用同一 Φ。--hid-p 0 + frozen 时与重构前实现
        （gnet(z0_norm)、单次 expm、720 步 bmm 后 dec）逐位等价。
        coef_mode="regen"（逐步重生成变体，未进入主结果）：逐 step 由该步解码
        状态 ẑ_k=D_θ(ξ_k[:d]) 重生成系数 G_k，各步的 Φ_k 可不同。
        ctrl_mode="time"（形式 B）：逐步注入 Δ·b_θ(t_k)，t_k=t0+k·Δ（t0_unix
        为逐样本绝对 Unix 秒，必传）；每步范数帽 ‖b_k‖≤ctrl_r/(STEPS·Δ) ⇒
        窗口总注入 ≤ ctrl_r（与 H 无关）；Δ=0 退化样本注入为 0。
        hid_p=0 时 ξ=φ、G=M（B=C=0 的退化形式），两个分支均无需额外判断。
        返回归一化预测 (B,6)。"""
        T = self.torch
        B, d = z0_norm.shape[0], self.d
        xi = self.enc(z0_norm)
        if self.hid_p > 0:
            if self.h0_mode == "net":
                h0 = self.hid_net_h0(z0_norm).to(xi.dtype)   # 逐样本输入条件化初值
            else:
                h0 = self.hid_h0.view(1, self.hid_p).expand(B, self.hid_p).to(xi.dtype)
            xi = T.cat([xi, h0], dim=1)
        dsp = delta_s.view(B, 1, 1)
        # 控制输入序列（形式 B）：一次向量化前向算全窗口，720 步循环里逐步取出
        c_seq = None
        if self.ctrl_mode == "time":
            assert t0_unix is not None, "ctrl-mode=time 需要 rollout(..., t0_unix=...)"
            ks = T.arange(STEPS, device=self.device, dtype=T.float64)
            # double 精度构造 τ 网格：Unix 秒 ~1.6e9，float32 只有 ~7 位有效数字
            tau = ((t0_unix.to(T.float64).view(B, 1)
                    + ks.view(1, -1) * delta_s.to(T.float64).view(B, 1)
                    - self.t_ref) / self.t_span).to(xi.dtype)      # (B,STEPS)
            braw = self.ctrl_net(tau.reshape(-1, 1)).view(B, STEPS, -1)  # (B,STEPS,d+p)
            dc = delta_s.clamp(min=1.0).view(B, 1, 1)
            cap = (self.ctrl_r / (STEPS * dc) if self.norm_mode == "step"
                   else self.ctrl_r / STEPS)                     # 逐样本每步范数帽
            nrm = braw.flatten(2).norm(dim=2).clamp(min=1e-12).view(B, STEPS, 1)
            braw = braw * T.clamp(cap / nrm, max=1.0)
            c_seq = braw * delta_s.view(B, 1, 1)                   # ‖c_k‖≤ctrl_r/STEPS
        if self.coef_mode == "frozen":
            Phi = T.linalg.matrix_exp(self._blocks(z0_norm, delta_s) * dsp)
            for k in range(STEPS):
                xi = T.bmm(Phi, xi.unsqueeze(-1)).squeeze(-1)
                if c_seq is not None:
                    xi = xi + c_seq[:, k]
        else:
            for k in range(STEPS):
                zk = self.dec(xi[:, :d])             # 逐步解码：仅用于生成该步系数
                A = self._blocks(zk, delta_s)
                xi = T.bmm(T.linalg.matrix_exp(A * dsp), xi.unsqueeze(-1)).squeeze(-1)
                if c_seq is not None:
                    xi = xi + c_seq[:, k]
        out = self.dec(xi[:, :d])
        return out + z0_norm if self.dec_residual else out

    def state_dict(self):
        sd = {**{"enc." + n: q for n, q in self.enc.state_dict().items()},
              **{"gnet." + n: q for n, q in self.gnet.state_dict().items()},
              **{"dec." + n: q for n, q in self.dec.state_dict().items()}}
        for nm, net in zip(("hid_b", "hid_c", "hid_s", "hid_lam"), self.hid_nets):
            sd.update({nm + "." + n: q for n, q in net.state_dict().items()})
        # 初值口径二选一（h0_mode=const 存 hid_h0；net 存 hid_h0net.*），
        # 两者的键互不相同 ⇒ 载入时口径错配会被严格加载暴露（Missing key(s)）
        if self.hid_net_h0 is not None:
            sd.update({"hid_h0net." + n: q
                       for n, q in self.hid_net_h0.state_dict().items()})
        if self.hid_h0 is not None:
            sd["hid_h0"] = self.hid_h0.detach()
        if self.ctrl_net is not None:
            sd.update({"ctrl." + n: q for n, q in self.ctrl_net.state_dict().items()})
        return {k: v.cpu() for k, v in sd.items()}


def _load_state(model, state, device):
    """把 ckpt（enc./gnet./dec./hid* 段）载入模型（课程 stage 间 warm-start）。
    隐状态初值口径须与 ckpt 严格一致（const↔hid_h0、net↔hid_h0net.*），
    不匹配立即报错，避免宽松加载掩盖口径错配。"""
    has_ctrl = any(k.startswith("ctrl.") for k in state)
    if (model.ctrl_net is not None) != has_ctrl:
        raise RuntimeError(
            f"控制输入口径不匹配: model(ctrl_mode={model.ctrl_mode}) "
            f"vs ckpt(ctrl keys={has_ctrl})")
    if model.hid_p > 0:
        has_net = any(k.startswith("hid_h0net.") for k in state)
        has_const = "hid_h0" in state
        if (model.hid_net_h0 is not None) != has_net or \
                (model.hid_h0 is not None) != has_const:
            raise RuntimeError(
                f"隐状态初值口径不匹配: model(h0_mode={model.h0_mode}, "
                f"hid_p={model.hid_p}) vs ckpt(const={has_const}, net={has_net})")
    model.enc.load_state_dict({k[4:]: v.to(device) for k, v in state.items()
                               if k.startswith("enc.")})
    model.gnet.load_state_dict({k[5:]: v.to(device) for k, v in state.items()
                                if k.startswith("gnet.")})
    model.dec.load_state_dict({k[4:]: v.to(device) for k, v in state.items()
                               if k.startswith("dec.")})
    for nm, net in zip(("hid_b", "hid_c", "hid_s", "hid_lam"), model.hid_nets):
        pre = nm + "."
        net.load_state_dict({k[len(pre):]: v.to(device) for k, v in state.items()
                             if k.startswith(pre)})
    if model.hid_net_h0 is not None:
        # 严格加载：ckpt 缺 hid_h0net.* 时抛 Missing key(s)，暴露 h0 口径错配
        pre = "hid_h0net."
        model.hid_net_h0.load_state_dict({k[len(pre):]: v.to(device)
                                          for k, v in state.items()
                                          if k.startswith(pre)})
    if model.ctrl_net is not None:
        # 严格加载：ckpt 缺 ctrl.* 时上方口径检查已拦截，此处键集合必齐
        pre = "ctrl."
        model.ctrl_net.load_state_dict({k[len(pre):]: v.to(device)
                                        for k, v in state.items()
                                        if k.startswith(pre)})
    if model.hid_h0 is not None and "hid_h0" in state:
        with torch.no_grad():
            model.hid_h0.copy_(state["hid_h0"].to(device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, nargs="+", default=["667-676"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sched", default="cosine",
                    choices=["cosine", "const", "cos-restart"],
                    help="lr 调度：cosine=每级独立 T_max 的余弦退火（规范）；"
                         "const=常数 lr 不衰减（消融）；cos-restart=短周期 cosine "
                         "重启（每 --cycle-epochs 一个完整衰减周期，末级长预算的"
                         "正确形式：保留衰减机制又兑现预算）")
    ap.add_argument("--cycle-epochs", type=int, default=50,
                    help="cos-restart 的周期长度（ep）；Adam 状态跨周期延续")
    ap.add_argument("--eval-every", type=int, default=5,
                    help="每 N 个 epoch 评一次训练集 MAE（0=每 epoch）；默认 5 省算力")
    ap.add_argument("--activation", default="gelu", choices=["gelu", "silu"],
                    help="MLP 激活；silu 即 swish（统一作用于 enc/gnet/dec）")
    ap.add_argument("--d-lift", type=int, default=D_LIFT,
                    help="升维维数 d；配合 --hid-p 0 可做维度匹配对照（d=32+hid-p）")
    ap.add_argument("--lift-mode", default="mlp", choices=["mlp", "identity"],
                    help="提升表示口径：mlp=学习式 enc/dec（主配置）；"
                         "identity=恒等升维（d 必须为 6，enc/dec 均为恒等映射，"
                         "算子在归一化六维状态上直接传播，用于提升表示消融）")
    ap.add_argument("--hidden", type=int, default=HIDDEN,
                    help="MLP 宽度（enc/gnet/dec 及四个隐状态系数网络与 h0 网络"
                         "全部共用此宽度；默认 128 = 主配置）")
    ap.add_argument("--hid-p", type=int, default=HID_P,
                    help="结构化隐状态维数 p（0=关闭，B=C=0 的退化形式；系数口径"
                         "另由 --coef-mode 控制）")
    ap.add_argument("--hid-r", type=float, default=HID_R,
                    help="隐状态耦合的窗口级增长预算，与 R_TOTAL 同口径相加，"
                         "窗口级增长上界恒 e^{R_TOTAL+hid-r}")
    ap.add_argument("--lam-floor", type=float, default=HID_LAM_FLOOR,
                    help="逐 step 无量纲衰减率下界（结构性 Hurwitz 保证）")
    ap.add_argument("--lam-init", type=float, default=HID_LAM_INIT,
                    help="衰减率 λ 的初始化值（softplus 偏置反解）")
    ap.add_argument("--hid-init-std", type=float, default=HID_INIT_STD,
                    help="初始隐状态小尺度正态初始化的 std（禁全零）")
    ap.add_argument("--hid-couple", type=int, default=1, choices=[0, 1],
                    help="1=启用 B/C 耦合（主配置）；0=B=C=0 消融（隔离耦合贡献）")
    ap.add_argument("--coef-mode", default="frozen", choices=["frozen", "regen"],
                    help="系数驱动口径：frozen（默认，论文现行语义）=系数由锚点 "
                         "z0_norm 生成一次后整窗冻结（配 --hid-p 0 与重构前实现逐位"
                         "等价）；regen=每步由该步解码状态重生成（变体，未进入主结果）")
    ap.add_argument("--h0-mode", default="net", choices=["net", "const"],
                    help="初始隐状态口径（仅 --hid-p>0 生效）：net（默认，论文主配置）"
                         "=输入条件化网络 H_θ(z_t0)（6→h→h→p，末层 "
                         "std=--hid-init-std），逐样本自由度；const=可学习常数参数、"
                         "与样本无关（小尺度正态 std，消融对照）；两种口径均为一次"
                         "前向，开销≈0")
    ap.add_argument("--norm-mode", default="step", choices=["step", "fixed"],
                    help="增长预算口径：step=β 与耦合帽按 Δ 归一（主配置）；"
                         "fixed=去掉 Δ 归一（窗口上界 ∝ H 的消融臂）")
    ap.add_argument("--ctrl-mode", default="off", choices=["off", "time"],
                    help="逐步时变控制输入（形式 B）：ξ_{k+1}=Φ_k·ξ_k+Δ·b_θ(t_k)，"
                         "b_θ 只吃绝对时间 τ=(t−t_ref)/t_span（训练集 t0 min/max "
                         "定标），输出 d+p 维注入全状态；每步范数帽 ‖b‖≤ctrl_r/"
                         "(STEPS·Δ) ⇒ 窗口总注入 ≤ ctrl_r（与 H 无关）；off=关闭"
                         "（默认，行为与关闭前逐位一致）")
    ap.add_argument("--ctrl-r", type=float, default=CTRL_R,
                    help="控制输入的窗口级注入预算（与 R_TOTAL 同口径相加理解："
                         "末态偏离 ≤ e^{R_TOTAL+hid_r}·(‖ξ0‖+ctrl_r)）")
    ap.add_argument("--curriculum", action="store_true",
                    help="课程学习：9 个档位级（H≤0.5h→240h 升序累积集）+ 全档末级"
                         "（--final-epochs，默认 epochs/10）；stage k 从上一级最优 "
                         "ckpt warm-start，级内重置 Adam/cosine")
    ap.add_argument("--final-epochs", type=int, default=None,
                    help="课程模式全档末级的 epoch 数（720h 首次进入训练的阶段）；"
                         "缺省 = epochs/10")
    ap.add_argument("--resume", default=None,
                    help="从指定 ckpt(.pt) warm-start 续训（单阶段全档，"
                         "用于课程跑完后追加预算；归一化统计随本 run 重算，须同 seed）")
    ap.add_argument("--final-lr", type=float, default=None,
                    help="全档末级独立学习率（默认同 --lr）；720h 梯度垄断下"
                         "主 lr 的高 lr 段有拽出 basin 的系统性风险")
    ap.add_argument("--max-batches", type=int, default=0,
                    help="调试用：每 epoch 仅训练前 N 个 batch（0=不限，主配置不启用）")
    ap.add_argument("--split", default="random", choices=["random", "time"],
                    help="random=随机50/50(原协议); time=时间外推(训练取最早50%%历元, 测试在其后+gap)")
    ap.add_argument("--gap-hours", type=float, default=720.0,
                    help="时间外推切分训练/测试间隔(小时), 默认720=最长预测时长")
    ap.add_argument("--train-frac", type=float, default=0.5,
                    help="时间外推下训练集占最早历元的比例(默认0.5)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="Adam 权重衰减(默认0)")
    ap.add_argument("--dec-residual", action="store_true",
                    help="解码器输出相对锚点的残差(输出=dec+z0_norm)")
    ap.add_argument("--val-gap", action="store_true",
                    help="用训练/测试之间的 gap 区样本作验证集选 ckpt(不看测试集)")
    ap.add_argument("--val-tail", type=float, default=0.0,
                    help="随机划分下从训练集按时间最晚切出该比例作验证集(默认0=关闭)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outroot", default=str(paths.RUNS_DIR))
    args = ap.parse_args()
    if len(args.seeds) == 1 and "-" in args.seeds[0]:
        a, b = args.seeds[0].split("-")
        seeds = list(range(int(a), int(b) + 1))       # 范围语义：667-676 → 667..676
    else:
        seeds = [int(s) for s in args.seeds]
    if args.lift_mode == "identity" and args.d_lift != 6:
        ap.error("--lift-mode identity 要求 --d-lift 6（恒等升维的维数等于状态维数）")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    df = load_dataset()
    r0 = df[["X_base_real", "Y_base_real", "Z_base_real"]].to_numpy() / 1000.0   # km
    v0 = df[["dX_base_real", "dY_base_real", "dZ_base_real"]].to_numpy() / 1000.0  # km/s
    t0 = df["unixTime_base"].to_numpy(dtype=np.float64)
    t1 = df["unixTime_predict"].to_numpy(dtype=np.float64)
    tgt = df[["X_predict_real", "Y_predict_real", "Z_predict_real"]].to_numpy() / 1000.0
    tgtv = df[["dX_predict_real", "dY_predict_real", "dZ_predict_real"]].to_numpy() / 1000.0
    sg = df[["X_predict_sgdp4", "Y_predict_sgdp4", "Z_predict_sgdp4"]].to_numpy() / 1000.0
    tg = df["time_pred_group"].to_numpy()
    z0 = np.concatenate([r0, v0], axis=1).astype(np.float64)          # (N,6)
    tgt6 = np.concatenate([tgt, tgtv], axis=1).astype(np.float64)     # (N,6) t1 真值状态
    dt = (t1 - t0)                                                    # s
    n = len(df)

    for seed in seeds:
        ts = time.strftime("%Y%m%d-%H%M%S")
        tag = "_6d" + args.activation + ("_curr" if args.curriculum else "") \
            + ("_constlr" if args.sched == "const" else "") \
            + (f"_cosre{args.cycle_epochs}" if args.sched == "cos-restart" else "") \
            + (f"_hid{args.hid_p}" if args.hid_p > 0 else "") \
            + ("_nocouple" if args.hid_p > 0 and not args.hid_couple else "") \
            + ("_h0net" if args.hid_p > 0 and args.h0_mode == "net" else "") \
            + ("_tctrl" if args.ctrl_mode == "time" else "") \
            + ("_frozen" if args.coef_mode == "frozen" else "") \
            + ("_fixnorm" if args.norm_mode == "fixed" else "") \
            + ("_nolit" if args.lift_mode == "identity" else "") \
            + (f"_h{args.hidden}" if args.hidden != HIDDEN else "") \
            + (f"_tf{args.train_frac:g}" if args.train_frac != 0.5 else "") \
            + (f"_wd{args.weight_decay:g}" if args.weight_decay else "") \
            + ("_decres" if args.dec_residual else "") \
            + ("_valgap" if args.val_gap else "") \
            + ("_res" if args.resume else "")
        if args.split == "time":
            tag += "_timesplit"
        run = Path(args.outroot) / f"{ts}_elift-scdml_d{args.d_lift}_e{args.epochs}_lr{args.lr}_s{seed}_{tag}"
        run.mkdir(parents=True, exist_ok=True)
        log_f = open(run / "log.txt", "w")

        def log(msg):
            print(msg, flush=True)
            log_f.write(msg + "\n")
            log_f.flush()

        log(f"[seed {seed}] device={device} run={run.name}")
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        if args.split == "time":
            order = np.argsort(t0, kind="stable")
            tr = order[:int(n * args.train_frac)]
            gap_s = args.gap_hours * 3600.0
            te = np.where(t0 >= t0[tr].max() + gap_s)[0]
            val = (np.where((t0 > t0[tr].max()) & (t0 < t0[tr].max() + gap_s))[0]
                   if args.val_gap else np.array([], dtype=int))
            import datetime as _dt
            _f = lambda u: _dt.datetime.utcfromtimestamp(float(u)).strftime("%Y-%m-%d")
            log(f"  时间外推切分: 训练=最早{args.train_frac*100:.0f}%历元 [{_f(t0[tr].min())} ~ {_f(t0[tr].max())}], "
                f"间隔{args.gap_hours:g}h, 测试=[{_f(t0[te].min())} ~ {_f(t0[te].max())}]; "
                f"train={len(tr)} test={len(te)} gap={n - len(tr) - len(te)}"
                f"{f'(其中{len(val)}个作验证)' if args.val_gap else ''}")
        else:
            perm = rng.permutation(n)
            tr, te = perm[:n // 2], perm[n // 2:]
            val = np.array([], dtype=int)
            if args.val_tail > 0:
                tr_sorted = tr[np.argsort(t0[tr], kind="stable")]
                n_val = int(len(tr_sorted) * args.val_tail)
                val, tr = tr_sorted[-n_val:], tr_sorted[:-n_val]
                log(f"  随机划分+尾部验证: train={len(tr)} val={len(val)}(训练集最晚{args.val_tail*100:.0f}%历元) test={len(te)}")

        med = np.median(z0[tr], 0)
        iqr = np.subtract(*np.percentile(z0[tr], [75, 25], axis=0))
        iqr[iqr == 0] = 1.0
        z0_n = (z0 - med) / iqr
        # 六维监督：t1 真值状态（位置+速度，d*_predict_real 列）全部入损失；
        # 同一组 med/iqr 统计量作用于 z0 与 t1 状态（同状态空间）
        tgt_n = (tgt6 - med) / iqr

        w0 = float(np.median(np.linalg.norm(np.cross(z0[tr, :3], z0[tr, 3:]), axis=1)
                             / np.linalg.norm(z0[tr, :3], axis=1) ** 2))
        log(f"  w0={w0:.4e} rad/s (训练集锚点 |r×v|/|r|² 中位数)")
        # 控制输入的时间定标：训练集 t0 min/max（与归一化统计量同源，防测试泄漏）
        t_ref_v = float(t0[tr].min())
        t_span_v = max(float(t0[tr].max() - t0[tr].min()), 1.0)
        # 课程级预算：末级（全档，720h 首次进入训练）单独给定，其余均分
        fin_ep = args.final_epochs if args.final_epochs is not None \
            else max(1, args.epochs // 10)
        ep_st = (args.epochs - fin_ep) // (len(TIMES) - 1) if args.curriculum else args.epochs
        cfg = dict(seed=seed, epochs=args.epochs, batch=args.batch, lr=args.lr,
                   final_lr=args.final_lr,
                   d=args.d_lift, hidden=args.hidden, steps=STEPS,
                   r_total=R_TOTAL, device=device, n=n, activation=args.activation,
                   supervision="6d",
                   hid_p=args.hid_p, hid_r=args.hid_r,
                   hid_couple=(bool(args.hid_couple) if args.hid_p > 0 else None),
                   lam_floor=(args.lam_floor if args.hid_p > 0 else None),
                   lam_init=(args.lam_init if args.hid_p > 0 else None),
                   hid_init_std=(args.hid_init_std if args.hid_p > 0 else None),
                   coef_mode=args.coef_mode,
                   h0_mode=(args.h0_mode if args.hid_p > 0 else None),
                   norm_mode=args.norm_mode,
                   split=args.split, train_frac=args.train_frac,
                   weight_decay=args.weight_decay, dec_residual=bool(args.dec_residual),
                   val_gap=bool(args.val_gap), val_tail=args.val_tail,
                   gap_hours=(args.gap_hours if args.split == "time" else None),
                   lift_mode=args.lift_mode,
                   ctrl_mode=args.ctrl_mode,
                   ctrl_r=(args.ctrl_r if args.ctrl_mode == "time" else None),
                   t_ref=(t_ref_v if args.ctrl_mode == "time" else None),
                   t_span=(t_span_v if args.ctrl_mode == "time" else None),
                   curriculum=args.curriculum,
                   stage_epochs=ep_st if args.curriculum else None,
                   final_epochs=fin_ep if args.curriculum else None,
                   sched=args.sched, cycle_epochs=args.cycle_epochs,
                   resume=args.resume,
                   w0=w0)
        (run / "config.json").write_text(json.dumps(cfg, indent=2))

        model = ELiftSCDML(device, w0,
                           act=args.activation, d=args.d_lift,
                           hidden=args.hidden, hid_p=args.hid_p,
                           hid_r=args.hid_r,
                           lam_floor=args.lam_floor, lam_init=args.lam_init,
                           hid_init_std=args.hid_init_std,
                           hid_couple=bool(args.hid_couple),
                           coef_mode=args.coef_mode, h0_mode=args.h0_mode,
                           norm_mode=args.norm_mode,
                           ctrl_mode=args.ctrl_mode, ctrl_r=args.ctrl_r,
                           t_ref=t_ref_v, t_span=t_span_v,
                           lift_mode=args.lift_mode,
                           dec_residual=bool(args.dec_residual))
        if args.resume:  # 续训：载入已有 ckpt 作初始权重（归一化统计不变）
            _load_state(model, torch.load(args.resume, map_location="cpu"), device)
            log(f"  续训   : 从 {args.resume} warm-start（优化器/调度器重置）")
        z0_t = torch.from_numpy(z0_n.astype(np.float32)).to(device)
        dt_t = torch.from_numpy((dt / STEPS).astype(np.float32)).to(device)
        t0_t = torch.from_numpy(t0).to(device)          # float64 Unix 秒（ctrl 定标用）
        tgt_t = torch.from_numpy(tgt_n.astype(np.float32)).to(device)
        med_t = torch.from_numpy(med.astype(np.float32)).to(device)
        iqr_t = torch.from_numpy(iqr.astype(np.float32)).to(device)
        ztr_t, dttr_t, tgttr_t = z0_t[tr], dt_t[tr], tgt_t[tr]  # 训练子集（连续）
        zval_t, dtval_t, tgtval_t = z0_t[val], dt_t[val], tgt_t[val]  # gap 验证集
        t0tr_t = t0_t[tr]                                        # 同上（时间锚）

        # ── 本次实验全量超参数（写入 log.txt，供核查；config.json 同源）──
        beta_hi = R_TOTAL / (args.d_lift * 0.5 * 3600)    # H=0.5h 档（β 随 H 递减）
        beta_lo = R_TOTAL / (args.d_lift * 720 * 3600)    # H=720h 档
        beta_step = R_TOTAL / STEPS                  # 每步增长预算（各档恒定）
        skew_cap_v = 3.0 * w0
        act_name = "swish(SiLU)" if args.activation == "silu" else "GELU"
        cfg["beta_formula"] = "R_TOTAL/(d*H) 逐样本"
        cfg["beta_range"] = [beta_lo, beta_hi]
        cfg["eval_every"] = args.eval_every
        (run / "config.json").write_text(json.dumps(cfg, indent=2))
        log("  ══════════ 本次实验超参数 ══════════")
        log(f"  模型   : d={args.d_lift} hidden={args.hidden} 激活={act_name} "
            f"{'enc=dec=Identity（恒等提升）' if args.lift_mode == 'identity' else 'enc(6→h→h→d)'} "
            f"gnet(6→h→h→d²,末层std={G_INIT_STD:.1e}) "
            f"{'dec=Identity' if args.lift_mode == 'identity' else 'dec(d→h→h→6)'}")
        log(f"         : h={args.hidden} 为全部 MLP 共用宽度（enc/gnet/dec 与 B_θ/C_θ/"
            f"S_θ/α_θ/h0 网络同宽）；默认 {HIDDEN}")
        log(f"  算子   : M=β_b·tanh(sym)+κ_w·tanh(skew); β_b=R_TOTAL/(d·H_b) 逐样本 "
            f"∈[{beta_lo:.3e},{beta_hi:.3e}] (R_TOTAL={R_TOTAL}); "
            f"每步增长预算 d·β_b·Δ_b={beta_step:.4e} 恒定 ⇒ 窗口上界 e^{R_TOTAL:.3f}; "
            f"κ_w=3·w0={skew_cap_v:.4e} rad/s; "
            f"gnet旋转块偏置=atanh(w0/κ_w)={math.atanh(min(w0 / skew_cap_v, 0.999)):.6f}")
        if args.hid_p > 0:
            h0_txt = ("H_θ(z_t0) 输入条件化网络(6→h→h→p,末层std="
                      f"{args.hid_init_std:g})" if args.h0_mode == "net"
                      else f"可学习常数参数(小尺度正态 std={args.hid_init_std:g},"
                           "与样本无关)")
            log(f"  隐状态 : p={args.hid_p} 单块; 系数=四个独立网络 "
                f"B_θ(6→{args.d_lift * args.hid_p})/C_θ(6→{args.hid_p * args.d_lift})/"
                f"S_θ(6→{args.hid_p ** 2})/α_θ(6→{args.hid_p}); "
                f"耦合={'ON' if args.hid_couple else 'OFF(消融 B=C=0)'}; "
                f"D=S-Sᵀ-diag(λ), λ=max(softplus,λ_floor={args.lam_floor:g}), "
                f"λ_init={args.lam_init:g}, S偏置=0; "
                f"‖B‖_F,‖C‖_F ≤ hid_r/(STEPS·Δ) (hid_r={args.hid_r:g}); "
                f"窗口增长上界 e^{{{R_TOTAL + args.hid_r:.3f}}}; "
                f"h0={h0_txt}; 解码仍只取 φ 块")
            log(f"  隐初值 : 口径={args.h0_mode}"
                + ("（H_θ(z_t0) 输入条件化，逐样本自由度，"
                   f"末层 std={args.hid_init_std:g}，禁全零）" if args.h0_mode == "net"
                   else f"（可学习常数参数，与样本无关，std={args.hid_init_std:g}，禁全零）"))
        else:
            log("  隐状态 : 关闭（--hid-p 0，B=C=0 的退化形式）；系数口径见下行")
        if args.ctrl_mode == "time":
            log(f"  控制   : 逐步时变 b_θ(t_k): 1→h→h→{args.d_lift + args.hid_p}, "
                f"τ=(t−t_ref)/t_span, t_ref={t_ref_v:.0f}s "
                f"span={t_span_v / 86400:.1f}d (训练集t0定标); "
                f"注入 Δ·b_k, ‖b_k‖≤ctrl_r/(STEPS·Δ) (ctrl_r={args.ctrl_r:g}); "
                f"窗口总注入≤ctrl_r (与H无关); ξ_{{k+1}}=Φ_k·ξ_k+Δ·b_θ(t_k)")
        log(f"  递推   : 分块一阶递推 STEPS={STEPS} 步, Δ=H/STEPS "
            f"(0.5h→{0.5 * 3600 / STEPS:.2f}s, 720h→{720 * 3600 / STEPS:.1f}s); "
            f"禁用整窗矩阵指数; 系数口径="
            + ("frozen（锚点 z0_norm 生成一次后整窗冻结，单次 expm）"
               if args.coef_mode == "frozen" else "regen（逐步重生成）"))
        log(f"  损失   : MSE(状态6维,归一化); 坐标=km,km/s")
        log(f"  优化   : Adam lr={args.lr:g} + "
            + ({"cosine": "CosineAnnealingLR(每 stage 独立 T_max)",
               "const": "常数 lr（无衰减，消融）",
               "cos-restart": f"短周期 cosine 重启(每 {args.cycle_epochs} ep 一个"
                              f"完整衰减周期，Adam 跨周期延续)"}[args.sched])
            + f"; batch={args.batch} grad_clip={GRAD_CLIP} seed={seed}")
        if args.curriculum:
            log(f"  课程   : {len(TIMES)} 级（H 升序累积集 H≤H_k ×{len(TIMES) - 1}"
                f"（0.5h→240h，每级 {ep_st} ep）+ 全档末级 {fin_ep} ep，逐级 warm-start；"
                f"720h 仅在末级首次进入训练")
        else:
            log(f"  课程   : 关闭（单阶段全档 {args.epochs} ep）")
        log(f"  数据   : n={n} 训练={len(tr)} 测试={len(te)} 切分={'时间外推' if args.split=='time' else '随机50/50'}; "
            f"归一化=训练集z0 median/IQR(同作用于t1状态6维)")
        log(f"  检查点 : 按训练集目标(6维)MAE保留最优权重 (monitor=mae)")
        log(f"  fail-fast: 首现非有限loss立即终止并输出崩溃点诊断")
        log("  ══════════════════════════════════")

        gen = torch.Generator().manual_seed(0)
        n_tr = len(tr)
        # 课程学习：9 个档位级（H 升序，累积集 {H ≤ H_k}，0.5h→240h）+
        # 全档末级（--final-epochs，720h 首次进入训练）；每级从上一级最优
        # ckpt warm-start，级内重置 Adam/调度器/最优跟踪；余数 epochs 并入末级。
        if args.curriculum:
            stages = []
            for k, h in enumerate(TIMES[:-1]):
                selk = np.where(np.isin(tg[tr], TIMES[:k + 1]))[0]
                stages.append((selk, ep_st, f"stage{k + 1}(H≤{h:g}h)"))
            stages.append((np.arange(n_tr),
                           args.epochs - ep_st * (len(TIMES) - 1), "stage10(全档)"))
        else:
            stages = [(np.arange(n_tr), args.epochs, "single")]
        bounds = np.cumsum([s[1] for s in stages])
        total_ep = int(bounds[-1])
        best = {"mae": float("inf"), "state": None, "epoch": -1}
        prev_state = None
        last_fin: dict = {}  # 最近一个有限 epoch 的统计（fail-fast 时随异常输出）
        cur_si, ep = -1, 0
        for ep_g in range(total_ep):
            si = int(np.searchsorted(bounds, ep_g, side="right"))
            sel, n_ep, tag = stages[si]
            ep = ep_g - (0 if si == 0 else int(bounds[si - 1]))
            if si != cur_si:  # 进入新 stage：warm-start + 重置优化器/调度器/最优跟踪
                if prev_state is not None:
                    _load_state(model, prev_state, device)
                    log(f"  ── {tag}: 从上一 stage 最优权重 warm-start ──")
                cur_si = si
                zsel_t, dtsel_t, tgtsel_t = \
                    ztr_t[sel], dttr_t[sel], tgttr_t[sel]
                tsel_t = t0tr_t[sel]
                n_sel = len(sel)
                # 末级（全档，720h 首次进入）可用独立低 lr：720h 残差垄断 ~95%
                # 梯度信号，主 lr 的高 lr 段会把模型拽出联合 basin（seed 669/676
                # 复现的系统性失败模式）；低 lr 起步等效于直接在衰减末端作业
                stage_lr = (args.final_lr if (args.final_lr is not None
                                              and "全档" in tag) else args.lr)
                opt = torch.optim.Adam(model.params, lr=stage_lr,
                                   weight_decay=args.weight_decay)
                log(f"  ── {tag}: {n_sel} 样本, {n_ep} epochs, lr={stage_lr:g} ──")
                if args.sched == "cos-restart" and n_ep > args.cycle_epochs:
                    # 仅长级启用重启；短级（级长 ≤ 周期）退化为整级 cosine，
                    # 与规范配置一致（stage1-9 的 30ep 完整衰减不被周期污染）
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=max(1, args.cycle_epochs))
                elif args.sched in ("cosine", "cos-restart"):
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep))
                else:  # const
                    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
                best = {"mae": float("inf"), "state": None, "epoch": -1}
            for m in model.mods: m.train()
            order = torch.randperm(n_sel, generator=gen).to(device)
            # GPU 侧累加（L0：消除每 batch 的 .item() 同步，epoch 末统一取回）
            zdev = torch.zeros((), device=device)
            tot_l_g, tot_p_g = zdev.clone(), zdev.clone()
            gn_g, mx_g = zdev.clone(), zdev.clone()
            nb = 0
            _te0 = time.time()
            n_lim = (min(n_sel, args.batch * args.max_batches)
                     if args.max_batches else n_sel)
            for i in range(0, n_lim, args.batch):
                idx = order[i:i + args.batch]
                pred = model.rollout(zsel_t[idx], dtsel_t[idx], tsel_t[idx])
                z_phys = pred * iqr_t + med_t
                mx_g = torch.maximum(mx_g, z_phys[:, :3].norm(dim=-1).max().detach())
                l_pred = ((pred - tgtsel_t[idx]) ** 2).mean()
                loss = l_pred
                if not bool(torch.isfinite(loss) & torch.isfinite(l_pred)):
                    # fail-fast（单次同步）
                    raise RuntimeError(
                        f"non-finite loss @ {tag} ep{ep + 1} batch{i // args.batch}: "
                        f"l_pred={l_pred.item():.4e} "
                        f"max|pred_pos|={mx_g.item():.4e} km (last finite: {last_fin})")
                opt.zero_grad()
                loss.backward()
                gn_g = torch.maximum(gn_g, torch.nn.utils.clip_grad_norm_(
                    model.params, GRAD_CLIP).detach())
                opt.step()
                n_i = idx.numel()
                tot_l_g = tot_l_g + loss.detach() * n_i
                tot_p_g = tot_p_g + l_pred.detach() * n_i
                nb += n_i
            if args.sched == "cos-restart" and ep > 0 and ep % args.cycle_epochs == 0:
                # 周期重启：lr 回升到初值开始新衰减周期（SGDR 式，Adam 状态延续）
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=max(1, args.cycle_epochs))
                log(f"  ── {tag}: cosine 周期 {ep // args.cycle_epochs + 1} 重启"
                    f" (T_max={args.cycle_epochs}) ──")
            sched.step()
            tot_l, tot_p = tot_l_g.item() / nb, tot_p_g.item() / nb
            gn_ep, mx_pred_ep = gn_g.item(), mx_g.item()
            # 训练集目标 MAE（归一化），对应 R monitor="mae"；--eval-every 降频省算力
            do_eval = (ep == 0) or (ep == n_ep - 1) or \
                (args.eval_every > 0 and (ep + 1) % args.eval_every == 0)
            cur_mae = None
            if do_eval:
                with torch.no_grad():
                    for m in model.mods: m.eval()
                    if len(val) > 0:
                        ev_z, ev_d, ev_t = zval_t, dtval_t, tgtval_t
                    else:
                        ev_z, ev_d, ev_t = zsel_t, dtsel_t, tgtsel_t
                    maes = []
                    for i in range(0, len(ev_z), args.batch):
                        sl = slice(i, min(i + args.batch, len(ev_z)))
                        p = model.rollout(ev_z[sl], ev_d[sl], None)
                        maes.append((p - ev_t[sl]).abs().mean())
                    cur_mae = float(torch.stack(maes).mean().item())
                if cur_mae < best["mae"]:
                    best = {"mae": cur_mae, "state": model.state_dict(), "epoch": ep}
            last_fin = {"ep": ep + 1, "loss": tot_l, "l_pred": tot_p,
                        "gn": gn_ep, "mx_pred": mx_pred_ep,
                        "mae": cur_mae if cur_mae is not None else best["mae"]}
            if (ep + 1) % 5 == 0 or ep == 0:
                mstr = f"{cur_mae:.6f}" if cur_mae is not None else \
                    f"(skip→best {best['mae']:.6f})"
                log(f"  ep{ep+1:3d}/{n_ep} [{tag}] loss={tot_l:.6f} l_pred={tot_p:.6f} "
                    f"gn={gn_ep:.3e} max|pred|={mx_pred_ep:.1f}km "
                    f"train_mae={mstr} (best ep{best['epoch']}) "
                    f"t={time.time() - _te0:.0f}s(nb={nb // args.batch})")
            if ep == n_ep - 1:  # stage 结束：留存该 stage 最优 ckpt 供下一 stage warm-start
                torch.save(best["state"], run / f"ckpt_stage{si + 1}.pt")
                log(f"  [{tag}] 结束: best_ep={best['epoch']} train_mae={best['mae']:.6f} "
                    f"→ 保存 ckpt_stage{si + 1}.pt")
                prev_state = best["state"]
        _load_state(model, best["state"], device)
        torch.save(best["state"], run / "ckpt.pt")

        # 评测（测试半区，逐档）；--max-batches 调试时截断测试行（正式运行不启用）
        te_eval = te if not args.max_batches else te[:args.batch * args.max_batches]
        for m in model.mods: m.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(te_eval), args.batch):
                tid = te_eval[i:i + args.batch]
                p = model.rollout(z0_t[tid], dt_t[tid], t0_t[tid])
                preds.append((p * iqr_t + med_t).cpu().numpy())
        pred = np.vstack(preds)                     # (N_te,6) 物理单位 km, km/s
        sp_model = np.linalg.norm(tgt[te_eval] - pred[:, :3], axis=1)
        sv_model = np.linalg.norm(tgtv[te_eval] - pred[:, 3:], axis=1)   # 速度误差 km/s
        sp_base = np.linalg.norm(tgt[te_eval] - sg[te_eval], axis=1)
        rows = []
        for t in TIMES:
            m = tg[te_eval] == t
            rows.append({"t": t, "n": int(m.sum()),
                         "base_mean_km": float(sp_base[m].mean()),
                         "model_mean_km": float(sp_model[m].mean()),
                         "model_median_km": float(np.median(sp_model[m])),
                         "model_rmse_km": float(np.sqrt((sp_model[m] ** 2).mean())),
                         "model_vel_rmse_kms": float(np.sqrt((sv_model[m] ** 2).mean())),
                         "improvement_pct": float(100 * (1 - sp_model[m].mean() / sp_base[m].mean()))})
        with open(run / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        log(f"  [seed {seed}] best_ep={best['epoch']} " +
            " ".join(f"{t}h:{r['model_mean_km']:.2f}(base {r['base_mean_km']:.2f})"
                     for t, r in zip(TIMES, rows)))
        log("  [seed %d] vel_rmse: " % seed +
            " ".join(f"{t}h:{r['model_vel_rmse_kms']:.4f}km/s" for t, r in zip(TIMES, rows)))
        log_f.close()


if __name__ == "__main__":
    main()
