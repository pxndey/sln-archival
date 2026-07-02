"""One-shot runner: re-runs every fig1 plot script with `Figure.savefig`
monkey-patched so each `.png` write also emits a sibling `.svg`.
"""
from pathlib import Path
import runpy
import traceback

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

_orig_savefig = Figure.savefig


def _patched_savefig(self, fname, *args, **kw):
    _orig_savefig(self, fname, *args, **kw)
    p = Path(str(fname))
    if p.suffix.lower() == ".png":
        kw_svg = {k: v for k, v in kw.items() if k != "dpi"}
        _orig_savefig(self, p.with_suffix(".svg"), *args, **kw_svg)


Figure.savefig = _patched_savefig


SCRIPTS = [
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-a/_plot_d1p1_raw_traces.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-b/_plot_d1p1_spikes.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-b/b-2/_plot_d1p1_probe_window.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-c/_plot_d1p1_xy.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-f/_plot_base_transformer_arch.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-g/_plot_d1p1_3proj.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-h/_plot_sln_early_late_overlay.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-i/_plot_dredge_motion.py",
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-j/_plot_tether_mp_vs_sln.py",
]

# part-d / part-e need an --argparse; run separately below.

for s in SCRIPTS:
    print(f"\n========== {s} ==========")
    try:
        runpy.run_path(s, run_name="__main__")
    except SystemExit:
        pass
    except Exception:
        traceback.print_exc()


# part-d / part-e: argparse-based, need stem injection
import sys


def run_with_argv(path, argv):
    saved = sys.argv
    sys.argv = [path] + argv
    print(f"\n========== {path}  argv={argv} ==========")
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit:
        pass
    except Exception:
        traceback.print_exc()
    finally:
        sys.argv = saved


run_with_argv(
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-d/compare_localization_methods.py",
    ["--stem", "dataset1_p1",
     "--out-dir", "/scratch/ap7151/neurips-week/99_figures/fig1/part-d/_regen"],
)
run_with_argv(
    "/scratch/ap7151/neurips-week/99_figures/fig1/part-e/pairwise_corr.py",
    ["--stem", "dataset1_p1",
     "--out-dir", "/scratch/ap7151/neurips-week/99_figures/fig1/part-e/_regen"],
)
