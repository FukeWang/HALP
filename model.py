"""Calderón et al. 2025 (ESWA 281:127453) 最优模型 gru(svmmj)+mov+vel(XYZ,MPT) 的 PyTorch 复现。

规格严格取自 train_gru_XYZ_MPT_model.R:
- 双输入: seq (10, 15) → GRU(64)；non_seq (11,) → Dense(64)（线性，无激活）
- concat(128) → Dense(256,relu) → 残差 x + Dense(256,relu)(x)
             → Dense(128,relu) → 残差 x + Dense(128,relu)(x)
             → Dense(64,relu) → Dense(1)
- Adam(默认 lr=1e-3)、MSE、batch=128、epochs=100、按训练 MAE 保留最优权重（对应 R 的
  checkpoint monitor="mae"，无验证集）
- X/Y/Z 三个轴各自独立训练一个单输出模型（XYZ）；每个预测时域单独建模（MPT）
- 归一化: 训练集 median/IQR（分位用线性插值，与 R type 7 一致），seq/非序列/目标各自独立
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GRUResidualNet(nn.Module):
    def __init__(self, n_seq_feat: int = 15, n_t: int = 10, n_non_seq: int = 11):
        super().__init__()
        self.gru = nn.GRU(input_size=n_seq_feat, hidden_size=64, batch_first=True)
        self.non_seq_proj = nn.Linear(n_non_seq, 64)  # R: layer_dense(64)，线性
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 128)
        self.fc5 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, seq: torch.Tensor, non_seq: torch.Tensor) -> torch.Tensor:
        g, _ = self.gru(seq)                 # (B, 10) 取最后时刻
        z = torch.cat([g[:, -1, :], self.non_seq_proj(non_seq)], dim=1)  # (B, 128)
        x = self.relu(self.fc1(z))
        x = x + self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = x + self.relu(self.fc4(x))
        x = self.relu(self.fc5(x))
        return self.out(x)                   # (B, 1) 归一化误差


@torch.no_grad()
def eval_mae(model: nn.Module, seq: torch.Tensor, non_seq: torch.Tensor,
             y: torch.Tensor, batch: int = 4096) -> float:
    """归一化空间中的 MAE（对应 R 的 metrics="mae"）。"""
    model.eval()
    tot, n = 0.0, y.shape[0]
    for i in range(0, n, batch):
        p = model(seq[i:i + batch], non_seq[i:i + batch])
        tot += (p - y[i:i + batch]).abs().sum().item()
    return tot / n


def train_one(model: nn.Module, seq_tr: torch.Tensor, non_tr: torch.Tensor, y_tr: torch.Tensor,
              epochs: int = 100, batch: int = 128, lr: float = 1e-3,
              device: str = "cpu", verbose: bool = False) -> dict:
    """训练单个轴模型；按训练集 MAE 保留最优权重（复刻 R 的 checkpoint 行为）。"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = y_tr.shape[0]
    best = {"mae": float("inf"), "state": None, "epoch": -1}
    gen = torch.Generator().manual_seed(0)  # epoch 内 shuffle（与 keras shuffle=True 对应）
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, nb = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            p = model(seq_tr[idx], non_tr[idx])
            loss = loss_fn(p, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()
            nb += idx.numel()
        mae = eval_mae(model, seq_tr, non_tr, y_tr, batch)
        if mae < best["mae"]:
            best = {"mae": mae, "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                    "epoch": ep}
        if verbose and (ep + 1) % 20 == 0:
            print(f"    epoch {ep+1:3d}/{epochs}  train_mse={tot/nb:.6f}  train_mae={mae:.6f}")
    model.load_state_dict(best["state"])
    return best
