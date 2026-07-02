"""Build a PowerPoint summarizing all figures in
/scratch/tjv235/lab_research/sfm/05_proposed_al032/figs.

Layout per stem (sln_dredge_AL032_<date>_s<shank>):
  Slide 1: top-level   — raster_top_bottom (left) + entropy_timeseries (right)
  Slide 2: comparison  — 3 rows (raw / mp_dredge / sln_iter)
                         × 3 cols (raster / pairwise_corr / entropy)
"""
from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt

MAX_DIM = 1100  # px; downsample any image larger than this
JPEG_Q  = 78


def _downsampled(path: Path) -> io.BytesIO | None:
    try:
        im = Image.open(path)
        im.load()
    except Exception:
        return None
    w, h = im.size
    scale = min(1.0, MAX_DIM / max(w, h))
    if scale < 1.0:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                       Image.LANCZOS)
    buf = io.BytesIO()
    if im.mode in ("RGBA", "P"):
        im = im.convert("RGB")
    im.save(buf, format="JPEG", quality=JPEG_Q, optimize=True)
    buf.seek(0)
    return buf

FIGS = Path("/scratch/tjv235/lab_research/sfm/05_proposed_al032/figs")
OUT  = Path("/scratch/tjv235/zigzag_compare/AL032_figs.pptx")

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

METHODS = ["raw", "mp_dredge", "sln_iter"]
COMPARISON_TYPES = ["raster.png", "pairwise_corr.png", "entropy_timeseries.png"]


def add_title_slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    tb = s.shapes.add_textbox(Inches(1), Inches(2.5), Inches(11), Inches(1.5))
    tf = tb.text_frame; tf.word_wrap = True
    tf.text = "AL032 — 05_proposed pipeline figures"
    tf.paragraphs[0].runs[0].font.size = Pt(40)
    tb2 = s.shapes.add_textbox(Inches(1), Inches(4.0), Inches(11), Inches(1))
    tb2.text_frame.text = (
        "Per-(session, shank) raster + entropy + 3-method comparison "
        "(raw / mp_dredge / sln_iter)"
    )
    tb2.text_frame.paragraphs[0].runs[0].font.size = Pt(20)


def add_label(slide, text, left, top, width, height, size=14, bold=False):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame; tf.margin_left = Pt(2); tf.margin_top = Pt(2)
    tf.text = text
    r = tf.paragraphs[0].runs[0]
    r.font.size = Pt(size); r.font.bold = bold


def add_picture_fit(slide, path: Path, left, top, width, height):
    if not path.exists():
        add_label(slide, f"(missing) {path.name}", left, top, width, height,
                  size=10)
        return
    buf = _downsampled(path)
    if buf is None:
        add_label(slide, f"(unreadable) {path.name}", left, top, width,
                  height, size=10)
        return
    slide.shapes.add_picture(buf, left, top, width=width, height=height)


def add_topfigs_slide(prs, stem_dir: Path):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_label(s, stem_dir.name, Inches(0.3), Inches(0.15),
              Inches(13), Inches(0.5), size=22, bold=True)
    # Two side-by-side images, large.
    half_w = Inches(6.4); h = Inches(6.2)
    add_label(s, "raster_top_bottom", Inches(0.3), Inches(0.75),
              Inches(6), Inches(0.3), size=12, bold=True)
    add_label(s, "entropy_timeseries", Inches(6.85), Inches(0.75),
              Inches(6), Inches(0.3), size=12, bold=True)
    add_picture_fit(s, stem_dir / "raster_top_bottom.png",
                    Inches(0.3), Inches(1.1), half_w, h)
    add_picture_fit(s, stem_dir / "entropy_timeseries.png",
                    Inches(6.85), Inches(1.1), half_w, h)


def add_comparison_slide(prs, stem_dir: Path):
    cmp_dir = stem_dir / "comparison"
    if not cmp_dir.exists():
        return
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_label(s, f"{stem_dir.name} — comparison",
              Inches(0.3), Inches(0.1), Inches(13), Inches(0.4),
              size=20, bold=True)

    # Acceptance summary if present.
    acc_path = cmp_dir / "acceptance.json"
    if acc_path.exists():
        try:
            acc = json.loads(acc_path.read_text())
            verdict = acc.get("verdict", acc.get("pass", "?"))
            txt = f"acceptance: {verdict}"
            for k in ("rho_raw", "rho_mp_dredge", "rho_sln_iter",
                     "ent_raw", "ent_mp_dredge", "ent_sln_iter"):
                if k in acc:
                    txt += f"  |  {k}={acc[k]:.3f}"
            add_label(s, txt, Inches(0.3), Inches(0.55),
                      Inches(13), Inches(0.3), size=10)
        except Exception:
            pass

    # 3 rows × 3 cols grid.
    top0 = Inches(1.0)
    left0 = Inches(0.9)
    cell_w = Inches(4.05)
    cell_h = Inches(2.05)
    # Column headers
    for j, ct in enumerate(COMPARISON_TYPES):
        add_label(s, ct.replace(".png", ""),
                  left0 + j * cell_w, Inches(0.85),
                  cell_w, Inches(0.25), size=11, bold=True)
    # Row headers
    for i, m in enumerate(METHODS):
        add_label(s, m,
                  Inches(0.1), top0 + i * cell_h + Inches(0.7),
                  Inches(0.75), Inches(0.4), size=11, bold=True)
        for j, ct in enumerate(COMPARISON_TYPES):
            p = cmp_dir / m / ct
            add_picture_fit(s, p,
                            left0 + j * cell_w,
                            top0 + i * cell_h,
                            cell_w - Inches(0.05),
                            cell_h - Inches(0.05))


def main():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    add_title_slide(prs)

    stems = sorted([d for d in FIGS.iterdir() if d.is_dir()])
    for i, d in enumerate(stems, 1):
        print(f"[{i}/{len(stems)}] {d.name}", flush=True)
        add_topfigs_slide(prs, d)
        add_comparison_slide(prs, d)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Wrote {OUT}  ({len(prs.slides)} slides, {len(stems)} stems)")


if __name__ == "__main__":
    main()
