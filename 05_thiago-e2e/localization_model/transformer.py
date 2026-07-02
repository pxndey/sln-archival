"""TransformerRowCol10 baseline + TransformerRowColCentroidXY10 variant.

The variant adds an absolute-probe-frame centroid (x, y) global feature: a
small MLP encodes the per-spike centroid xy and concatenates with the pooled
transformer output before the regression head. Per-token row+col discrete
embeddings are unchanged.

Per-channel local (x, y) coords would be redundant here: with the deterministic
5-row x 2-col sliding window in build_session_h5.py, every spike's 10 channels
collapse to the same 10 positions in the centroid frame
(x in {-16, +16}, y in {-30, -15, 0, 15, 30}). Absolute centroid xy is the only
geometric quantity that actually varies per spike.
"""
from __future__ import annotations

import torch
import torch.nn as nn

import config as cfg


class TransformerRowCol10(nn.Module):
    INPUT_ROWS     = cfg.INPUT_ROWS       # 5
    INPUT_COLS     = cfg.INPUT_COLS       # 2
    INPUT_CHANNELS = cfg.INPUT_CHANNELS   # 10
    INPUT_TIME     = cfg.INPUT_TIME       # 90

    def __init__(
        self,
        d_model:   int   = 128,
        num_heads: int   = 8,
        num_layers: int  = 4,
        dim_ff:    int   = 256,
        dropout:   float = 0.10,
        head_dim1: int   = 128,
        head_dim2: int   = 64,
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
        self.head = nn.Sequential(
            nn.Linear(d_model, head_dim1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_dim1, head_dim2), nn.GELU(), nn.Dropout(dropout / 2),
            nn.Linear(head_dim2, 3),
        )
        k = torch.arange(self.INPUT_CHANNELS, dtype=torch.long)
        self.register_buffer("row_ids", k // self.INPUT_COLS, persistent=False)
        self.register_buffer("col_ids", k %  self.INPUT_COLS, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.token_proj(x)
        t = t + self.row_embed(self.row_ids)[None, :, :]
        t = t + self.col_embed(self.col_ids)[None, :, :]
        t = self.encoder(t)
        t = t.mean(dim=1)
        return self.head(t)


class TransformerRowColCentroidXY10(nn.Module):
    """RowCol transformer + centroid_xy global feature concatenated to pooled output."""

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
        # x: (B, 10, T); centroid_xy_normed: (B, 2) z-scored absolute probe coords
        t = self.token_proj(x)
        t = t + self.row_embed(self.row_ids)[None, :, :]
        t = t + self.col_embed(self.col_ids)[None, :, :]
        t = self.encoder(t)
        v = t.mean(dim=1)                              # (B, d_model)
        g = self.centroid_mlp(centroid_xy_normed)      # (B, centroid_dim)
        h = torch.cat([v, g], dim=-1)
        return self.head(h)
