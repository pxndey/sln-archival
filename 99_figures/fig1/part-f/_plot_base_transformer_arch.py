"""Horizontal architecture diagram of `TransformerRowCol10`
(05_thiago-e2e/localization_model/transformer.py).

Main flow: 7 stages laid out left → right. Below the encoder block, an
inset shows the vertical sub-flow of one of the 4 identical pre-LN
encoder layers.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch

OUT = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-f/base_transformer_arch.png")

# ---------------------------------------------------------------------------
# canvas
# ---------------------------------------------------------------------------
FIG_W, FIG_H = 18, 7.5
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, 18)
ax.set_ylim(0, 7.5)
ax.set_aspect("equal")
ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.02)

# titles
ax.text(9, 7.05, "TransformerRowCol10 — base architecture",
        ha="center", va="center", fontsize=15, weight="bold")
ax.text(9, 6.65,
        "05_thiago-e2e / localization_model / transformer.py",
        ha="center", va="center", fontsize=9.5, color="#666",
        family="DejaVu Sans Mono")

# colours
C_INPUT  = "#cfe2f3"
C_PROJ   = "#d9ead3"
C_EMBED  = "#d9d2e9"
C_ENC    = "#fce5cd"
C_POOL   = "#e6e6e6"
C_HEAD   = "#f4cccc"
C_OUT    = "#fff2cc"
EDGE     = "#222"
TXT_GREY = "#444"

# ---------------------------------------------------------------------------
# main horizontal flow
# ---------------------------------------------------------------------------
ROW_Y   = 4.7      # vertical center of all main blocks
BOX_H   = 1.20
LABEL_DY = -BOX_H / 2 - 0.30   # shape label sits this far below box centre

# (label, subtitle, fc, w, shape_label)
stages = [
    ("Waveform x",                  "input",                     C_INPUT,  1.85, "(B, 10, 90)"),
    ("token_proj",                  "Linear  90 → 128",          C_PROJ,   2.10, "(B, 10, 128)"),
    ("+ row & col\nembeddings",     "row_embed (5×128)\ncol_embed (2×128)", C_EMBED, 2.10, "(B, 10, 128)"),
    ("Encoder × 4",                 "pre-LN  ·  8 heads\nFFN 128→256→128", C_ENC, 2.40, "(B, 10, 128)"),
    ("mean-pool",                   "over the 10 tokens",        C_POOL,   1.85, "(B, 128)"),
    ("Head MLP",                    "Lin 128→128→64→3\nGELU · Dropout", C_HEAD, 2.30, "(B, 3)"),
    ("Predicted xyz",               "output",                    C_OUT,    1.85, "(B, 3)"),
]

# layout: pack with constant gap
GAP = 0.45
total_w = sum(w for *_, w, _ in stages) + GAP * (len(stages) - 1)
x = (18 - total_w) / 2
centers = []
for label, sub, fc, w, shape in stages:
    cx = x + w / 2
    centers.append(cx)
    p = FancyBboxPatch((cx - w / 2, ROW_Y - BOX_H / 2), w, BOX_H,
                       boxstyle="round,pad=0.02,rounding_size=0.08",
                       fc=fc, ec=EDGE, lw=1.3, zorder=3)
    ax.add_patch(p)
    ax.text(cx, ROW_Y + 0.22, label,
            ha="center", va="center", fontsize=11.5, weight="bold")
    ax.text(cx, ROW_Y - 0.28, sub,
            ha="center", va="center", fontsize=8.6, color=TXT_GREY,
            family="DejaVu Sans Mono")
    ax.text(cx, ROW_Y + LABEL_DY, shape,
            ha="center", va="top", fontsize=9, color="#222",
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.2", fc="#fafafa", ec="#bbb", lw=0.7))
    x += w + GAP

# arrows between adjacent blocks
for i in range(len(centers) - 1):
    x0 = centers[i]     + stages[i][3]     / 2
    x1 = centers[i + 1] - stages[i + 1][3] / 2
    a = FancyArrowPatch((x0, ROW_Y), (x1, ROW_Y),
                        arrowstyle="-|>,head_width=1.6,head_length=2.4",
                        mutation_scale=5, lw=0.8, color="#444", zorder=2)
    ax.add_patch(a)

# ---------------------------------------------------------------------------
# encoder layer detail strip (below the encoder block)
# ---------------------------------------------------------------------------
ENC_IDX = 3
enc_cx = centers[ENC_IDX]

DETAIL_Y = 1.60
DETAIL_H = 1.85
detail_box_w = 12.0
detail_x0 = enc_cx - detail_box_w / 2

# outer panel
ax.add_patch(FancyBboxPatch((detail_x0, DETAIL_Y - DETAIL_H / 2),
                            detail_box_w, DETAIL_H,
                            boxstyle="round,pad=0.04,rounding_size=0.10",
                            fc="#fff7e6", ec="#aa7", lw=1.0, zorder=2))
ax.text(detail_x0 + 0.20, DETAIL_Y + DETAIL_H / 2 - 0.22,
        "one pre-LN encoder layer  (×4 stacked)",
        ha="left", va="center", fontsize=10, weight="bold", color="#7a5a1a")

# 6 sub-blocks: LN → MHA → +res → LN → FFN → +res, evenly spaced
sub_labels = [
    ("LayerNorm",     "#ffffff"),
    ("MHA  (8 heads,\ndropout 0.1)",  "#ffffff"),
    ("residual +",    "#fff0c0"),
    ("LayerNorm",     "#ffffff"),
    ("FFN  (Lin 128→256\nGELU · Lin 256→128)", "#ffffff"),
    ("residual +",    "#fff0c0"),
]
sub_w = 1.20
sub_h = 0.85
sub_y = DETAIL_Y - 0.22
n_sub = len(sub_labels)
inner_left  = detail_x0 + 0.45
inner_right = detail_x0 + detail_box_w - 0.45
sub_xs = [inner_left + (inner_right - inner_left) * i / (n_sub - 1)
          for i in range(n_sub)]

for (lab, fc), sx in zip(sub_labels, sub_xs):
    p = FancyBboxPatch((sx - sub_w / 2, sub_y - sub_h / 2), sub_w, sub_h,
                       boxstyle="round,pad=0.02,rounding_size=0.06",
                       fc=fc, ec="#888", lw=0.9, zorder=3)
    ax.add_patch(p)
    ax.text(sx, sub_y, lab, ha="center", va="center", fontsize=8.3)

for i in range(n_sub - 1):
    a = FancyArrowPatch((sub_xs[i] + sub_w / 2, sub_y),
                        (sub_xs[i + 1] - sub_w / 2, sub_y),
                        arrowstyle="-|>,head_width=1.2,head_length=1.8",
                        mutation_scale=4, lw=0.6, color="#888", zorder=2)
    ax.add_patch(a)

# dashed connector from main encoder block down to the detail panel
con = ConnectionPatch(xyA=(enc_cx, ROW_Y - BOX_H / 2 - 0.55),
                      xyB=(enc_cx, DETAIL_Y + DETAIL_H / 2),
                      coordsA="data", coordsB="data", axesA=ax, axesB=ax,
                      linestyle=(0, (3, 3)), lw=1.0, color="#aa7", zorder=1)
ax.add_artist(con)

# ---------------------------------------------------------------------------
# footer note: dimension legend, centred under the encoder detail panel
# ---------------------------------------------------------------------------
ax.text(enc_cx, DETAIL_Y - DETAIL_H / 2 - 0.40,
        "B = batch  ·  10 channels = 5 rows × 2 cols  ·  T = 90 samples",
        fontsize=9, color="#444", family="DejaVu Sans Mono",
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="#bbb", lw=0.7))

fig.savefig(OUT, dpi=800, bbox_inches="tight")
preview = OUT.with_name(OUT.stem + "_preview.png")
fig.savefig(preview, dpi=150, bbox_inches="tight")
print(f"wrote {OUT}")
print(f"wrote {preview}")
