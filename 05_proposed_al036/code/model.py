"""Vendored copy of TransformerRowColCentroidXY10 + helpers.

Source: 05_thiago-e2e/localization_model/transformer.py. Kept verbatim so
checkpoints from runs/raw2tpca_*/best_model.pt load by state_dict drop-in.

Output convention (must match thiago's pretraining):
    y = model(waveform, centroid_xy_normed)   # (B, 3) = (Δx, Δy, Δz)
    GL = centroid_xyz + y                     # global xyz, with z = α-depth
"""
from __future__ import annotations

import torch
import torch.nn as nn

import config as cfg


class TransformerRowColCentroidXY10(nn.Module):
    INPUT_ROWS     = cfg.INPUT_ROWS
    INPUT_COLS     = cfg.INPUT_COLS
    INPUT_CHANNELS = cfg.INPUT_CHANNELS
    INPUT_TIME     = cfg.INPUT_TIME

    def __init__(
        self,
        d_model:         int   = 128,
        num_heads:       int   = 8,
        num_layers:      int   = 4,
        dim_ff:          int   = 256,
        dropout:         float = 0.10,
        head_dim1:       int   = 128,
        head_dim2:       int   = 64,
        centroid_hidden: int   = 64,
        centroid_dim:    int   = 64,
    ):
        super().__init__()
        self.token_proj = nn.Linear(self.INPUT_TIME, d_model)
        self.row_embed  = nn.Embedding(self.INPUT_ROWS, d_model)
        self.col_embed  = nn.Embedding(self.INPUT_COLS, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.centroid_mlp = nn.Sequential(
            nn.Linear(2, centroid_hidden), nn.GELU(),
            nn.Linear(centroid_hidden, centroid_dim), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + centroid_dim, head_dim1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_dim1, head_dim2), nn.GELU(), nn.Dropout(dropout / 2),
            nn.Linear(head_dim2, 3),
        )
        k = torch.arange(self.INPUT_CHANNELS, dtype=torch.long)
        self.register_buffer("row_ids", k // self.INPUT_COLS, persistent=False)
        self.register_buffer("col_ids", k %  self.INPUT_COLS, persistent=False)

    def forward(self, x: torch.Tensor, centroid_xy_normed: torch.Tensor) -> torch.Tensor:
        t = self.token_proj(x)
        t = t + self.row_embed(self.row_ids)[None, :, :]
        t = t + self.col_embed(self.col_ids)[None, :, :]
        t = self.encoder(t)
        v = t.mean(dim=1)
        g = self.centroid_mlp(centroid_xy_normed)
        h = torch.cat([v, g], dim=-1)
        return self.head(h)


def preprocess_waveform(x: torch.Tensor) -> torch.Tensor:
    """Match 05_thiago-e2e/train.py preprocessing exactly."""
    return torch.clamp(x / cfg.PREPROC_SCALE, -cfg.PREPROC_CLAMP, cfg.PREPROC_CLAMP)


def normalize_centroid_xy(centroid_xy: torch.Tensor,
                          mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    m = mean.to(centroid_xy.device, centroid_xy.dtype)
    s = std.to(centroid_xy.device, centroid_xy.dtype)
    return (centroid_xy[:, :2] - m) / s


def load_pretrained(ckpt_path, device) -> TransformerRowColCentroidXY10:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TransformerRowColCentroidXY10().to(device)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model


# CUDA Efficient Attention's SDPA path errors out when the batch dim exceeds
# 65535 (per-spike batch on this transformer). High-activity bins in some
# recordings (e.g. dataset3_p1) push minibatches past this. Chunking the
# forward pass keeps gradient correctness intact (the head is per-spike).
SDPA_BATCH_CAP = 32_768

def chunked_forward(model, x: torch.Tensor, centroid_xy_normed: torch.Tensor,
                    chunk: int = SDPA_BATCH_CAP) -> torch.Tensor:
    """Forward pass that splits along dim 0 if the batch exceeds `chunk`."""
    N = x.shape[0]
    if N <= chunk:
        return model(x, centroid_xy_normed)
    parts = []
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        parts.append(model(x[s:e], centroid_xy_normed[s:e]))
    return torch.cat(parts, dim=0)
