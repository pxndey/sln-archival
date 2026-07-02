"""Build a PPTX of per-dataset pairwise-correlation comparisons.

One slide per partition (dataset{1,2,3}_p{1,2}); each slide shows the three
methods' T×T pairwise NCC heatmaps side by side:
    [ raw ]   [ mp_dredge ]   [ sln_iter ]
sourced from figs/sln_dredge_<stem>/comparison/<method>/pairwise_corr.png.

Title row: "<stem> — pairwise NCC ρ_{ij}"  with method labels under each
panel. Output: figs/pairwise_corr.pptx.

Requires python-pptx (installed in the pytorch-plotly.ext3 overlay).
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg

DATASETS = [f"dataset{d}_p{p}" for d in (1, 2, 3) for p in (1, 2)]
METHODS  = ["raw", "mp_dredge", "sln_iter"]


def add_slide(prs: Presentation, stem: str):
    """One slide: 3 pairwise_corr.png panels horizontally + per-panel labels."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    sw, sh = prs.slide_width, prs.slide_height          # EMUs

    # --- title bar
    title_h = Inches(0.45)
    tb = slide.shapes.add_textbox(0, Inches(0.1), sw, title_h)
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = f"{stem} — pairwise NCC ρᵢⱼ"
    r.font.size = Pt(24); r.font.bold = True

    # --- 3 panels
    margin   = Inches(0.25)
    panel_h  = sh - title_h - Inches(0.7)         # leave room for caption
    panel_w  = (sw - 4 * margin) / 3
    caption_h = Inches(0.35)
    panel_top = Inches(0.6)

    for i, method in enumerate(METHODS):
        img_path = (cfg.FIGS_DIR / f"sln_dredge_{stem}"
                    / "comparison" / method / "pairwise_corr.png")
        if not img_path.exists():
            print(f"[pptx] WARN: missing {img_path}; placeholder", flush=True)
            continue

        # fit-while-preserving-aspect into the panel box
        with Image.open(img_path) as im:
            iw, ih = im.size
        scale = min(panel_w / iw, panel_h / ih)
        w = int(iw * scale); h = int(ih * scale)

        left = margin + i * (panel_w + margin)
        # centre vertically in panel slot
        top  = panel_top + (panel_h - h) / 2
        # centre horizontally within own column
        left += (panel_w - w) / 2

        slide.shapes.add_picture(str(img_path), left, top, width=w, height=h)

        # per-panel caption
        cap_left = margin + i * (panel_w + margin)
        cap_top  = panel_top + panel_h + Inches(0.02)
        cap = slide.shapes.add_textbox(cap_left, cap_top, panel_w, caption_h)
        ctf = cap.text_frame
        cp = ctf.paragraphs[0]; cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run(); cr.text = method
        cr.font.size = Pt(16); cr.font.bold = True
        cr.font.color.rgb = RGBColor(0x33, 0x33, 0x33)


def main():
    prs = Presentation()
    prs.slide_width  = Inches(16)
    prs.slide_height = Inches(9)

    for stem in DATASETS:
        add_slide(prs, stem)

    out = cfg.FIGS_DIR / "pairwise_corr.pptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"[pptx] wrote {out}", flush=True)
    print(f"[pptx]   {len(DATASETS)} slides × {len(METHODS)} panels each", flush=True)


if __name__ == "__main__":
    main()
