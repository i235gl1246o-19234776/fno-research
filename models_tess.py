# -*- coding: utf-8 -*-
"""Модели для задачи TESS TOI vetting: FNO1d и бейзлайны (CNN, BiLSTM, Transformer)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ FNO1d
class SpectralConv1d(nn.Module):
    def __init__(self, in_c, out_c, modes):
        super().__init__()
        self.in_c, self.out_c, self.modes = in_c, out_c, modes
        scale = 1.0 / (in_c * out_c)
        self.w1 = nn.Parameter(scale * torch.rand(in_c, out_c, modes, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(in_c, out_c, modes, dtype=torch.cfloat))

    @staticmethod
    def _mul(x, w):
        return torch.einsum("bix,iox->box", x, w)

    def forward(self, x):
        b, c, L = x.shape
        x_ft = torch.fft.rfft(x, norm="ortho")
        out_ft = torch.zeros(b, self.out_c, L // 2 + 1, dtype=torch.cfloat, device=x.device)
        m = min(self.modes, L // 2 + 1)
        out_ft[:, :, :m] = self._mul(x_ft[:, :, :m], self.w1[:, :, :m])
        out_ft[:, :, -m:] = self._mul(x_ft[:, :, -m:], self.w2[:, :, :m])
        return torch.fft.irfft(out_ft, n=L, norm="ortho")


class FNOBlock1d(nn.Module):
    def __init__(self, width, modes, groups=8, local_k=1, residual=True):
        super().__init__()
        self.spec = SpectralConv1d(width, width, modes)
        self.local = nn.Conv1d(width, width, 1)
        self.conv = nn.Conv1d(width, width, local_k) if local_k > 1 else None
        self.local_k = local_k
        self.residual = residual
        self.gn = nn.GroupNorm(min(groups, width), width)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.spec(x) + self.local(x)
        if self.conv is not None:
            p = self.local_k // 2
            h = h + self.conv(F.pad(x, (p, p), mode="circular"))
        if self.residual:
            h = h + x
        return self.act(self.gn(h))


def _masked_pool(v, mask):
    w = mask.unsqueeze(1) if mask.dim() == 2 else mask
    w = w.clamp(min=0)
    return (v * w).sum(-1) / w.sum(-1).clamp(min=1.0)


class Heads(nn.Module):
    """Общие головы: sequence (пофазная) + scalar (планета vs FP, две башни) + aux-регрессии.
    Readout: masked avg, attention pool (по предсказанной маске), max и profile по K фазовым полосам."""
    def __init__(self, width, aux_dim, hidden=128, dropout=0.15, n_bands=0):
        super().__init__()
        self.seq = nn.Conv1d(width, 1, 1)
        self.n_bands = n_bands
        self.seq_tower = nn.Sequential(nn.Linear(3 * width + width * n_bands, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                       nn.Dropout(dropout), nn.Linear(hidden, 64), nn.GELU())
        self.aux_tower = nn.Sequential(nn.Linear(aux_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(64, 64), nn.GELU())
        self.seq_head = nn.Linear(64, 1)
        self.aux_head = nn.Linear(64, 1)
        self.reg = nn.Linear(3 * width + width * n_bands + aux_dim, 2)

    def forward(self, h, mask, aux):
        seq_logits = self.seq(h).squeeze(1)
        w0 = mask.unsqueeze(1).clamp(min=0) if mask.dim() == 2 else mask.clamp(min=0)
        z_avg = (h * w0).sum(-1) / w0.sum(-1).clamp(min=1.0)
        att = (torch.sigmoid(seq_logits).unsqueeze(1)) * w0
        z_att = (h * att).sum(-1) / att.sum(-1).clamp(min=1.0)
        h_m = h.masked_fill(w0 <= 0, -1e4)
        z_max = h_m.max(-1).values
        if self.n_bands > 0:
            num = F.adaptive_avg_pool1d(h * w0, self.n_bands)
            den = F.adaptive_avg_pool1d(w0, self.n_bands)
            band = (num / den.clamp(min=1e-3)) * (den > 0.05).float()
            band = band.flatten(1)
        else:
            band = h.new_zeros(h.shape[0], 0)
        feat = torch.cat([z_avg, z_att, z_max, band], dim=-1)
        za = torch.cat([feat, aux], dim=-1)
        cls_logit = (self.seq_head(self.seq_tower(feat)) + self.aux_head(self.aux_tower(aux))).squeeze(-1)
        return cls_logit, seq_logits, self.reg(za)


class FNO1dTransit(nn.Module):
    def __init__(self, in_ch=4, width=64, modes=24, depth=4, aux_dim=7, groups=8, local_k=1, residual=True, film=False):
        super().__init__()
        self.lift = nn.Conv1d(in_ch, width, 1)
        self.blocks = nn.ModuleList([FNOBlock1d(width, modes, groups, local_k, residual) for _ in range(depth)])
        self.film = film
        if film:
            self.aux_film = nn.Sequential(nn.Linear(aux_dim, 64), nn.GELU(), nn.Linear(64, 2 * width))
        self.heads = Heads(width, aux_dim)

    def forward(self, x, mask, aux):
        v = self.lift(x)
        if self.film:
            gamma_beta = self.aux_film(aux)
            gamma, beta = gamma_beta[:, :v.shape[1], None], gamma_beta[:, v.shape[1]:, None]
            v = v * (1.0 + gamma) + beta
        for blk in self.blocks:
            v = blk(v)
        return self.heads(v, mask, aux)


# ------------------------------------------------------------------ CNN baseline (AstroNet-like, dual heads)
class CNN1dTransit(nn.Module):
    def __init__(self, in_ch=4, width=64, aux_dim=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 48, 5, padding=2), nn.BatchNorm1d(48), nn.GELU(),
            nn.Conv1d(48, width, 5, stride=2, padding=2), nn.BatchNorm1d(width), nn.GELU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.BatchNorm1d(width), nn.GELU(),
        )
        # sequence head needs original length: upsample
        self.seq = nn.Sequential(nn.Conv1d(width, 32, 3, padding=1), nn.GELU(), nn.Conv1d(32, 1, 1))
        self.heads = Heads(width, aux_dim)

    def forward(self, x, mask, aux):
        h = self.net(x)
        h_up = F.interpolate(h, size=x.shape[-1], mode="linear", align_corners=False)
        return self.heads(h_up, mask, aux)


# ------------------------------------------------------------------ BiLSTM baseline
class LSTMTransit(nn.Module):
    def __init__(self, in_ch=4, hidden=48, aux_dim=7):
        super().__init__()
        self.rnn = nn.LSTM(in_ch, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.heads = Heads(2 * hidden, aux_dim)

    def forward(self, x, mask, aux):
        h, _ = self.rnn(x.transpose(1, 2))          # (B,L,2H)
        h = h.transpose(1, 2)
        return self.heads(h, mask, aux)


def sinusoidal_positions(L, d):
    pos = torch.arange(L, dtype=torch.float32)[:, None]
    i = torch.arange(d // 2, dtype=torch.float32)[None, :]
    ang = pos / (10000 ** (2 * i / d))
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)[None]


class TransformerTransit(nn.Module):
    """Лёгкий ViT-подобный бейзлайн: патчи по 4 бина (512 -> 128 токенов), 1-2 слоя self-attention."""
    def __init__(self, in_ch=4, d_model=48, nhead=4, layers=2, aux_dim=7, L=512, patch=4):
        super().__init__()
        self.patch = nn.Conv1d(in_ch, d_model, kernel_size=patch, stride=patch)
        self.patch_size = patch
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=96,
                                         dropout=0.1, batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.heads = Heads(d_model, aux_dim)

    def forward(self, x, mask, aux):
        B, C, L = x.shape
        tok = self.patch(x).transpose(1, 2)          # (B, L//p, D)
        n = tok.shape[1]
        tok = tok + sinusoidal_positions(n, tok.shape[-1]).to(tok.device)
        h = self.enc(tok).transpose(1, 2)            # (B, D, n)
        h = F.interpolate(h, size=L, mode="linear", align_corners=False)
        return self.heads(h, mask, aux)


# ------------------------------------------------------------------ MLP on flattened sequence (simple baseline)
class MLPTransit(nn.Module):
    def __init__(self, in_ch=4, L=512, aux_dim=7, hidden=256):
        super().__init__()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(in_ch * L, hidden), nn.GELU(), nn.Dropout(0.2),
                                nn.Linear(hidden, 64), nn.GELU())
        self.seq = nn.Linear(64, L)
        self.heads = Heads(64, aux_dim)

    def forward(self, x, mask, aux):
        z = self.fc(x).unsqueeze(-1).expand(-1, -1, x.shape[-1])
        return self.heads(z, mask, aux)


MODEL_REGISTRY = {
    "FNO1d": FNO1dTransit,
    "CNN1d": CNN1dTransit,
    "BiLSTM": LSTMTransit,
    "Transformer": TransformerTransit,
    "MLP": MLPTransit,
}


if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    B, L, C, A = 16, 512, 4, 7
    x = torch.randn(B, C, L); m = torch.ones(B, L); a = torch.randn(B, A)
    for name, cls in MODEL_REGISTRY.items():
        model = cls()
        n = sum(p.numel() for p in model.parameters())
        t0 = time.time()
        out = model(x, m, a)
        loss = out[0].sum() + out[1].sum() + out[2].sum()
        loss.backward()
        dt = time.time() - t0
        print(f"{name:12s} params={n/1e6:.2f}M  fwd+bwd(batch16)={dt*1000:.0f} ms")
