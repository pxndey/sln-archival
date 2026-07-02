"""Plot NP1.0 probe geometry: white probe body, yellow channels, tip-1000 um."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from probeinterface import Probe
from probeinterface.plotting import plot_probe

CODE_DIR = Path("/scratch/ap7151/neurips-week/09_compares/code")
sys.path.insert(0, str(CODE_DIR))
from probe_geom import _np1_4col_checkerboard  # noqa: E402


def build_np1_probe() -> Probe:
    positions = _np1_4col_checkerboard()
    probe = Probe(ndim=2, si_units="um", name="Neuropixels 1.0")
    probe.set_contacts(
        positions=positions,
        shapes="square",
        shape_params={"width": 12.0},
    )
    probe.set_device_channel_indices(np.arange(positions.shape[0]))
    probe.create_auto_shape(probe_type="tip", margin=25)
    return probe


def render(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = build_np1_probe()

    fig, ax = plt.subplots(figsize=(3.0, 6.0), constrained_layout=True)
    plot_probe(
        probe,
        ax=ax,
        with_contact_id=False,
        with_device_index=False,
        contact_kwargs={
            "facecolor": "yellow",
            "edgecolor": "black",
            "lw": 0.3,
            "alpha": 1.0,
        },
        probe_shape_kwargs={
            "facecolor": "white",
            "edgecolor": "black",
            "lw": 1.0,
            "alpha": 1.0,
        },
    )
    ax.set_ylim(-30, 1000)
    ax.set_xlabel("lateral x [um]", fontsize=14)
    ax.set_ylabel("depth y [um]", fontsize=14)
    ax.tick_params(labelsize=11)

    fig.savefig(out_dir / "np1_probe.png", dpi=800, format="png")
    fig.savefig(out_dir / "np1_probe.svg", format="svg")
    plt.close(fig)


if __name__ == "__main__":
    render(Path("/scratch/ap7151/neurips-week/09_compares/plots/probe-geo"))
