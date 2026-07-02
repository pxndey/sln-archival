"""4 single-waveform plots for D1P1: {early, late} × {raw, clean}.

raw   = H5 'waveforms'        (bandpassed extraction, no denoising)
clean = H5 'waveforms_tpca'   (tPCA-denoised reconstruction)

Each output file is one waveform: 10 stacked channel traces with a time
axis (squished horizontally) and channel labels on the left.
Earlier-recording spike → green, later-recording spike → red.
"""
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

H5 = Path("/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5")
OUT_DIR = Path("/scratch/ap7151/neurips-week/99_figures/fig1/part-b")

EARLY_GREEN = "#2ca02c"
LATE_RED = "#d62728"

with h5py.File(H5, "r") as f:
    fs = float(f.attrs["fs"])
    ms_before = float(f.attrs["ms_before"])
    ms_after = float(f.attrs["ms_after"])
    n_t = int(f.attrs["n_t"])
    si = f["sample_index"][:]
    amp = f["amplitude"][:]
    t_s = si / fs

    early = np.where(t_s < 30.0)[0]
    late = np.where(t_s > t_s.max() - 30.0)[0]
    # early: rank 500 by amplitude (moderate, slightly noisy) — shared with part-a.
    EARLY_RANK = 500
    i_e = int(early[np.argsort(amp[early])[EARLY_RANK]])
    # late: highest-amplitude spike in the last 30 s (unchanged).
    i_l = int(late[np.argmin(amp[late])])

    wf_e_raw = f["waveforms"][i_e]
    wf_l_raw = f["waveforms"][i_l]
    wf_e_clean = f["waveforms_tpca"][i_e]
    wf_l_clean = f["waveforms_tpca"][i_l]
    nbr_e = f["neighbor_channels"][i_e]
    nbr_l = f["neighbor_channels"][i_l]

t_ms = np.linspace(-ms_before, ms_after, n_t)

# per-spike offset: max PTP of (raw, clean) for the spike × 1.05.
# `offset_early` is identical to the offset part-a uses, so the two plots
# line up vertically.
def _ptp_offset(*wfs):
    return float(max((w.max(axis=1) - w.min(axis=1)).max() for w in wfs) * 1.05)


offset_early = _ptp_offset(wf_e_raw, wf_e_clean)
offset_late  = _ptp_offset(wf_l_raw, wf_l_clean)
print(f"offset early = {offset_early:.1f}   late = {offset_late:.1f}")


def render(wf, nbr, color, offset, out_path):
    """Portrait PNG render. SVG companion is added by the run-all wrapper."""
    n_ch = wf.shape[0]
    fig, ax = plt.subplots(figsize=(2.6, 7))
    fig.patch.set_alpha(0); ax.set_facecolor("none")
    for c in range(n_ch):
        ax.plot(t_ms, wf[c] + c * offset, color=color, lw=2.0,
                solid_capstyle="round", solid_joinstyle="round")
    ax.set_xlim(t_ms[0], t_ms[-1]); ax.set_ylim(-offset, n_ch * offset)
    ax.set_xlabel("Time relative to peak (ms)")
    ax.set_xticks([t_ms[0], 0, t_ms[-1]])
    ax.set_yticks([c * offset for c in range(n_ch)])
    ax.set_yticklabels([f"ch{nbr[c]}" for c in range(n_ch)], fontsize=8)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=800, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"wrote {out_path}")


render(wf_e_raw,   nbr_e, EARLY_GREEN, offset_early, OUT_DIR / "d1p1_early_raw.png")
render(wf_e_clean, nbr_e, EARLY_GREEN, offset_early, OUT_DIR / "d1p1_early_clean.png")
render(wf_l_raw,   nbr_l, LATE_RED,    offset_late,  OUT_DIR / "d1p1_late_raw.png")
render(wf_l_clean, nbr_l, LATE_RED,    offset_late,  OUT_DIR / "d1p1_late_clean.png")
