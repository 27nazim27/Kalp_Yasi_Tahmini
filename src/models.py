"""
models.py
=========
Yaş regresyonu için 1D-CNN modelleri.

ResNet1D: Ribeiro ve ark. (2020, Nat Commun) / Lima ve ark. (2021) EKG ResNet'inden esinlenen, 100 Hz
girdiye uyarlanmış artık ağ: kök evrişim + 4 artık blok (her blokta 2 kat alt örnekleme) + global
ortalama havuzlama + doğrusal çıkış. Girdi (B, 12, T), çıkış (B,) yaş [yıl].
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int, dropout: float):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Sequential(nn.MaxPool1d(stride, ceil_mode=True), nn.Conv1d(c_in, c_out, 1, bias=False))

    def forward(self, x):
        y = self.drop(torch.relu(self.bn1(self.conv1(x))))
        y = self.bn2(self.conv2(y))
        s = self.skip(x)[..., : y.shape[-1]]
        return torch.relu(y + s)


class ResNet1D(nn.Module):
    def __init__(self, in_ch: int = 12, channels=(64, 128, 196, 256, 320), kernel: int = 17,
                 dropout: float = 0.2, out_bias_init: float | None = None):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, channels[0], kernel, padding=kernel // 2, bias=False),
                                  nn.BatchNorm1d(channels[0]), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock1D(channels[i], channels[i + 1], kernel, 2, dropout)
                                      for i in range(len(channels) - 1)])
        self.head = nn.Linear(channels[-1], 1)
        if out_bias_init is not None:           # train yaş ortalaması: başlangıç tahmini ortalamadan başlar
            nn.init.constant_(self.head.bias, out_bias_init)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean(-1)).squeeze(-1)


def build_model(cfg: dict, out_bias_init: float | None = None) -> nn.Module:
    m = cfg["model"]
    if m["name"] != "resnet1d":
        raise ValueError(m["name"])
    return ResNet1D(channels=tuple(m["channels"]), kernel=m["kernel"], dropout=m["dropout"],
                    out_bias_init=out_bias_init)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
