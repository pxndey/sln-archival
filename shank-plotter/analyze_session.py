#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import io as sio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explore one AL032 session and generate a report plus plots."
    )
    parser.add_argument(
        "--session",
        type=Path,
        default=Path(
            "/scratch/am15577/UnitMatch/raw_data/extracted/AL032_2019-11-21"
        ),
        help="Path to a single extracted session directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/scratch/am15577/UnitMatch/data_exp"),
        help="Directory where reports, CSVs, JSON, and figures will be written.",
    )
    return parser.parse_args()


def human_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"


def lerp_color(color_a: tuple[int, int, int], color_b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return tuple(
        int(round(a + (b - a) * t)) for a, b in zip(color_a, color_b)
    )


def gradient_color(t: float) -> tuple[int, int, int]:
    palette = [
        (18, 42, 66),
        (42, 111, 151),
        (120, 188, 196),
        (241, 140, 67),
    ]
    if t <= 0:
        return palette[0]
    if t >= 1:
        return palette[-1]
    scaled = t * (len(palette) - 1)
    idx = int(scaled)
    frac = scaled - idx
    return lerp_color(palette[idx], palette[idx + 1], frac)


def scale_value(
    value: float,
    src_min: float,
    src_max: float,
    dst_min: float,
    dst_max: float,
) -> float:
    if src_max == src_min:
        return (dst_min + dst_max) / 2.0
    return dst_min + (value - src_min) * (dst_max - dst_min) / (src_max - src_min)


def draw_axes_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    x_label: str,
    y_label: str,
    font: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline=(60, 60, 60), width=1)
    draw.text((x0, y0 - 18), title, fill=(20, 20, 20), font=font)
    draw.text((x0, y1 + 6), x_label, fill=(20, 20, 20), font=font)
    draw.text((x0 + 6, y0 + 6), y_label, fill=(20, 20, 20), font=font)


def run_file_cmd(path: Path) -> str:
    try:
        completed = subprocess.run(
            ["file", "-b", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return ""
    return completed.stdout.strip()


def parse_meta_file(meta_path: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in meta_path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        meta[key] = value
    return meta


def classify_and_describe(rel_path: Path) -> tuple[str, str]:
    rel = rel_path.as_posix()
    name = rel_path.name
    parts = rel_path.parts

    if name.endswith(".ap.cbin"):
        return (
            "raw_recording",
            "Compressed SpikeGLX AP-band recording for this probe session.",
        )
    if name.endswith(".ap.ch"):
        return (
            "raw_recording",
            "JSON chunk index/header used to seek and decompress the paired .ap.cbin file.",
        )
    if name.endswith(".ap.meta"):
        return (
            "raw_recording",
            "SpikeGLX acquisition metadata: sampling rate, channel counts, probe identity, timing, and IMRO table.",
        )
    if name == "stimIDs.mat":
        return (
            "stimulus",
            "MATLAB array of stimulus identity codes for each presentation.",
        )
    if name == "stimTimes.mat":
        return (
            "stimulus",
            "MATLAB array of stimulus onset times in seconds.",
        )
    if rel == "ks/PreparedData.mat":
        return (
            "prepared_analysis",
            "MATLAB v7.3/HDF5 prepared-data container, likely written for downstream UnitMatch or cross-session analysis.",
        )

    if rel.startswith("ks/qMetrics/RawWaveforms/Unit") and name.endswith("_RawSpikes.npy"):
        return (
            "quality_metrics",
            "Per-unit raw waveform snippet tensor produced during qMetrics extraction.",
        )

    explicit: dict[str, tuple[str, str]] = {
        "ks/amplitudes.npy": (
            "kilosort_core",
            "Per-spike amplitude values from Kilosort output.",
        ),
        "ks/channel_map.npy": (
            "kilosort_core",
            "Mapping from Kilosort channel index to recorded channel id.",
        ),
        "ks/channel_positions.npy": (
            "kilosort_core",
            "Probe geometry for each recorded channel as x/y coordinates.",
        ),
        "ks/cluster_Amplitude.tsv": (
            "kilosort_core",
            "Cluster-level amplitude summary table.",
        ),
        "ks/cluster_ContamPct.tsv": (
            "kilosort_core",
            "Cluster-level contamination percentages.",
        ),
        "ks/cluster_group.tsv": (
            "kilosort_core",
            "Manual/Phy-style cluster labels such as good or mua.",
        ),
        "ks/cluster_KSLabel.tsv": (
            "kilosort_core",
            "Kilosort-assigned cluster labels.",
        ),
        "ks/params.py": (
            "kilosort_core",
            "Sorter parameter stub pointing to the raw recording and key acquisition settings.",
        ),
        "ks/pc_feature_ind.npy": (
            "kilosort_core",
            "Indices linking principal-component features to channels/templates.",
        ),
        "ks/pc_features.npy": (
            "kilosort_core",
            "Per-spike principal-component features used by Kilosort/Phy.",
        ),
        "ks/similar_templates.npy": (
            "kilosort_core",
            "Template similarity matrix across sorted templates.",
        ),
        "ks/spike_clusters.npy": (
            "kilosort_core",
            "Cluster assignment for every detected spike.",
        ),
        "ks/spike_pc_components.npy": (
            "kilosort_core",
            "Principal-component basis used for spike feature extraction.",
        ),
        "ks/spike_templates.npy": (
            "kilosort_core",
            "Template assignment for every detected spike.",
        ),
        "ks/spike_times.npy": (
            "kilosort_core",
            "Spike sample indices on the raw recording clock.",
        ),
        "ks/template_feature_ind.npy": (
            "kilosort_core",
            "Indices linking template features to channels/templates.",
        ),
        "ks/template_features.npy": (
            "kilosort_core",
            "Per-spike template feature values.",
        ),
        "ks/templates.npy": (
            "kilosort_core",
            "Template waveforms as time x channel tensors.",
        ),
        "ks/templates_ind.npy": (
            "kilosort_core",
            "Template-to-channel mapping array.",
        ),
        "ks/thresholds.npy": (
            "kilosort_core",
            "Per-template threshold values used by the sorter.",
        ),
        "ks/whitening_mat.npy": (
            "kilosort_core",
            "Whitening matrix applied during sorting.",
        ),
        "ks/whitening_mat_inv.npy": (
            "kilosort_core",
            "Inverse whitening matrix for reconstructing unwhitened waveforms.",
        ),
        "ks/_phy_spikes_subset.channels.npy": (
            "phy_support",
            "Subset of channels used by the Phy GUI for quick waveform browsing.",
        ),
        "ks/_phy_spikes_subset.spikes.npy": (
            "phy_support",
            "Subset of spike ids used by the Phy GUI.",
        ),
        "ks/_phy_spikes_subset.waveforms.npy": (
            "phy_support",
            "Subset of waveforms cached for the Phy GUI.",
        ),
        "ks/ibl_format/_kilosort_whitening.matrix.npy": (
            "ibl_export",
            "IBL-named export of the Kilosort whitening matrix.",
        ),
        "ks/ibl_format/channels.localCoordinates.npy": (
            "ibl_export",
            "IBL export of channel x/y coordinates.",
        ),
        "ks/ibl_format/channels.rawInd.npy": (
            "ibl_export",
            "IBL export of raw channel indices.",
        ),
        "ks/ibl_format/cluster_KSLabel.tsv": (
            "ibl_export",
            "IBL-side copy of the Kilosort label table.",
        ),
        "ks/ibl_format/cluster_metrics.csv": (
            "ibl_export",
            "Per-cluster metrics table with amplitude, firing rate, contamination, drift, and related QC fields.",
        ),
        "ks/ibl_format/clusters.amps.npy": (
            "ibl_export",
            "Per-cluster amplitude summary in IBL naming.",
        ),
        "ks/ibl_format/clusters.channels.npy": (
            "ibl_export",
            "Per-cluster peak or representative channel id.",
        ),
        "ks/ibl_format/clusters.depths.npy": (
            "ibl_export",
            "Per-cluster depth estimate on the probe.",
        ),
        "ks/ibl_format/clusters.peakToTrough.npy": (
            "ibl_export",
            "Per-cluster peak-to-trough waveform duration metric.",
        ),
        "ks/ibl_format/clusters.uuids.csv": (
            "ibl_export",
            "UUID table for clusters in IBL format.",
        ),
        "ks/ibl_format/clusters.waveforms.npy": (
            "ibl_export",
            "Representative per-cluster waveform snippets on a local channel neighborhood.",
        ),
        "ks/ibl_format/clusters.waveformsChannels.npy": (
            "ibl_export",
            "Channel ids corresponding to clusters.waveforms.npy.",
        ),
        "ks/ibl_format/params.py": (
            "ibl_export",
            "IBL-side parameter stub for this sorted session.",
        ),
        "ks/ibl_format/spikes.amps.npy": (
            "ibl_export",
            "Per-spike amplitudes in IBL naming.",
        ),
        "ks/ibl_format/spikes.clusters.npy": (
            "ibl_export",
            "Per-spike cluster assignments in IBL naming.",
        ),
        "ks/ibl_format/spikes.depths.npy": (
            "ibl_export",
            "Per-spike depth estimates on the probe.",
        ),
        "ks/ibl_format/spikes.samples.npy": (
            "ibl_export",
            "Per-spike raw sample indices in IBL naming.",
        ),
        "ks/ibl_format/spikes.templates.npy": (
            "ibl_export",
            "Per-spike template ids in IBL naming.",
        ),
        "ks/ibl_format/spikes.times.npy": (
            "ibl_export",
            "Per-spike times in seconds.",
        ),
        "ks/ibl_format/templates.amps.npy": (
            "ibl_export",
            "Per-template amplitude summary in IBL naming.",
        ),
        "ks/ibl_format/templates.waveforms.npy": (
            "ibl_export",
            "Per-template representative waveform snippets on local channels.",
        ),
        "ks/ibl_format/templates.waveformsChannels.npy": (
            "ibl_export",
            "Channel ids corresponding to templates.waveforms.npy.",
        ),
        "ks/ibl_format/whitening_mat_inv.npy": (
            "ibl_export",
            "IBL export of the inverse whitening matrix.",
        ),
        "ks/ibl_format/_phy_spikes_subset.channels.npy": (
            "ibl_export",
            "IBL-side copy of the Phy waveform channel subset.",
        ),
        "ks/ibl_format/_phy_spikes_subset.spikes.npy": (
            "ibl_export",
            "IBL-side copy of the Phy spike subset.",
        ),
        "ks/ibl_format/_phy_spikes_subset.waveforms.npy": (
            "ibl_export",
            "IBL-side copy of the Phy waveform subset.",
        ),
        "ks/qMetrics/_bc_parameters._bc_qMetrics.parquet": (
            "quality_metrics",
            "Parquet table of qMetrics parameter settings.",
        ),
        "ks/qMetrics/templates._bc_fractionRefractoryPeriodViolationsPerTauR.parquet": (
            "quality_metrics",
            "Parquet table of refractory-period violation metrics per template.",
        ),
        "ks/qMetrics/templates._bc_qMetrics.parquet": (
            "quality_metrics",
            "Parquet table of qMetrics outputs per template.",
        ),
        "ks/qMetrics/templates._bc_rawWaveformPeakChannels.npy": (
            "quality_metrics",
            "Peak channel per template used during raw-waveform quality analysis.",
        ),
        "ks/qMetrics/templates._bc_rawWaveforms.npy": (
            "quality_metrics",
            "Template-level raw waveform tensor used for quality metrics.",
        ),
        "ks/qMetrics/templates.qualityMetricDetailsforGUI.mat": (
            "quality_metrics",
            "MATLAB v7.3/HDF5 container with qMetrics details for GUI-style inspection.",
        ),
    }
    if rel in explicit:
        return explicit[rel]

    return ("other", "File not explicitly decoded; see filename, shape, and neighboring files for context.")


def inspect_npy(
    path: Path, raw_waveform_cache: dict[str, tuple[tuple[int, ...], str]]
) -> tuple[str, str, str]:
    cache_key = ""
    if "qMetrics/RawWaveforms" in path.as_posix():
        cache_key = "qmetrics_rawwaveform"
        if cache_key in raw_waveform_cache:
            shape, dtype = raw_waveform_cache[cache_key]
            return (str(shape), dtype, "")

    try:
        arr = np.load(path, mmap_mode="r")
    except Exception as exc:
        return ("", "", f"NumPy load error: {exc!r}")
    shape = tuple(int(v) for v in arr.shape)
    dtype = str(arr.dtype)
    if cache_key:
        raw_waveform_cache[cache_key] = (shape, dtype)
    return (str(shape), dtype, "")


def inspect_text_table(path: Path) -> tuple[str, str, str]:
    sep = "\t" if path.suffix == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    columns = ",".join(df.columns.astype(str))
    return (str(len(df)), columns, "")


def inspect_small_mat(path: Path) -> tuple[str, str]:
    try:
        data = sio.loadmat(path)
    except NotImplementedError:
        return ("", "MATLAB v7.3/HDF5 file; not parsed directly in this environment.")
    except Exception as exc:
        return ("", f"MATLAB load error: {exc!r}")
    keys = []
    for key, value in data.items():
        if key.startswith("__"):
            continue
        shape = getattr(value, "shape", None)
        keys.append(f"{key}:{tuple(shape) if shape is not None else type(value).__name__}")
    return ("; ".join(keys), "")


def inventory_session(session_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    raw_waveform_cache: dict[str, tuple[tuple[int, ...], str]] = {}

    for path in sorted(p for p in session_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(session_dir)
        category, description = classify_and_describe(rel)
        row = {
            "relative_path": rel.as_posix(),
            "size_bytes": str(path.stat().st_size),
            "size_human": human_bytes(path.stat().st_size),
            "category": category,
            "description": description,
            "shape": "",
            "dtype": "",
            "rows": "",
            "columns": "",
            "extra": "",
            "file_id": "",
        }

        if path.suffix == ".npy":
            shape, dtype, extra = inspect_npy(path, raw_waveform_cache)
            row["shape"] = shape
            row["dtype"] = dtype
            row["extra"] = extra
        elif path.suffix in {".tsv", ".csv"}:
            rows_count, columns, extra = inspect_text_table(path)
            row["rows"] = rows_count
            row["columns"] = columns
            row["extra"] = extra
        elif path.suffix == ".mat":
            keys, extra = inspect_small_mat(path)
            row["extra"] = keys or extra
        elif path.suffix == ".meta":
            meta = parse_meta_file(path)
            row["extra"] = (
                f"imSampRate={meta.get('imSampRate')}; "
                f"nSavedChans={meta.get('nSavedChans')}; "
                f"fileTimeSecs={meta.get('fileTimeSecs')}"
            )
        elif path.suffix == ".ch":
            header = json.loads(path.read_text())
            row["extra"] = (
                f"algorithm={header.get('algorithm')}; "
                f"chunks={max(len(header.get('chunk_bounds', [])) - 1, 0)}"
            )

        if path.suffix in {".mat", ".cbin", ".ch", ".parquet"}:
            row["file_id"] = run_file_cmd(path)

        rows.append(row)
    return rows


def build_summary(session_dir: Path) -> tuple[dict[str, object], dict[str, object]]:
    session_name = session_dir.name
    meta = parse_meta_file(next(session_dir.glob("*.ap.meta")))
    ks_dir = session_dir / "ks"
    ibl_dir = ks_dir / "ibl_format"

    sample_rate = float(meta["imSampRate"])
    file_time_secs = float(meta["fileTimeSecs"])
    saved_channels = int(meta["nSavedChans"])
    raw_file_size = int(meta["fileSizeBytes"])

    channel_positions = np.load(ks_dir / "channel_positions.npy", mmap_mode="r")
    spike_times_samples = np.load(ks_dir / "spike_times.npy", mmap_mode="r")
    spike_times_sec = np.load(ibl_dir / "spikes.times.npy", mmap_mode="r")
    spike_depths = np.load(ibl_dir / "spikes.depths.npy", mmap_mode="r")
    spike_amps = np.load(ibl_dir / "spikes.amps.npy", mmap_mode="r")
    cluster_depths = np.load(ibl_dir / "clusters.depths.npy", mmap_mode="r")
    cluster_waveforms = np.load(ibl_dir / "clusters.waveforms.npy", mmap_mode="r")
    waveform_channels = np.load(
        ibl_dir / "clusters.waveformsChannels.npy", mmap_mode="r"
    )
    cluster_group = pd.read_csv(ks_dir / "cluster_group.tsv", sep="\t")
    cluster_metrics = pd.read_csv(ibl_dir / "cluster_metrics.csv")
    stim_ids = sio.loadmat(session_dir / "stimIDs.mat")["stimIDsAll"].ravel()
    stim_times = sio.loadmat(session_dir / "stimTimes.mat")["stimTimesAll"].ravel()

    cluster_info = cluster_group.merge(cluster_metrics, on="cluster_id", how="left")
    label_counts = (
        cluster_info["group"].value_counts().sort_index().to_dict()
    )
    top_good = (
        cluster_info[cluster_info["group"] == "good"]
        .sort_values("spike_count", ascending=False)
        .head(6)
        .copy()
    )

    data = {
        "sample_rate_hz": sample_rate,
        "meta_file_time_secs": file_time_secs,
        "saved_channels": saved_channels,
        "recorded_neural_channels": int(meta["snsApLfSy"].split(",")[0]),
        "sync_channels": int(meta["snsApLfSy"].split(",")[2]),
        "compressed_file_bytes": next(session_dir.glob("*.ap.cbin")).stat().st_size,
        "raw_file_bytes_from_meta": raw_file_size,
        "channel_positions": channel_positions,
        "spike_times_samples": spike_times_samples,
        "spike_times_sec": spike_times_sec,
        "spike_depths": spike_depths,
        "spike_amps": spike_amps,
        "cluster_depths": cluster_depths,
        "cluster_waveforms": cluster_waveforms,
        "waveform_channels": waveform_channels,
        "cluster_info": cluster_info,
        "stim_ids": stim_ids,
        "stim_times": stim_times,
        "top_good": top_good,
    }

    summary = {
        "session_name": session_name,
        "session_path": str(session_dir),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "probe_part_number": meta.get("imDatPrb_pn"),
        "probe_serial": meta.get("imDatPrb_sn"),
        "recording_created_at": meta.get("fileCreateTime"),
        "sample_rate_hz": sample_rate,
        "recording_duration_sec_meta": file_time_secs,
        "recording_duration_sec_spikes": float(spike_times_sec[-1]),
        "saved_channels": saved_channels,
        "recorded_neural_channels": data["recorded_neural_channels"],
        "sync_channels": data["sync_channels"],
        "compressed_file_size_human": human_bytes(data["compressed_file_bytes"]),
        "raw_file_size_human_from_meta": human_bytes(raw_file_size),
        "compression_ratio_raw_over_cbin": raw_file_size / data["compressed_file_bytes"],
        "num_spikes": int(spike_times_samples.shape[0]),
        "num_clusters": int(cluster_group.shape[0]),
        "cluster_label_counts": label_counts,
        "num_stimuli": int(stim_times.shape[0]),
        "stimulus_time_range_sec": [float(stim_times.min()), float(stim_times.max())],
        "mean_cluster_firing_rate_hz": float(cluster_metrics["firing_rate"].mean()),
        "median_cluster_firing_rate_hz": float(cluster_metrics["firing_rate"].median()),
        "mean_cluster_contamination_pct": float(
            cluster_metrics["ks2_contamination_pct"].mean()
        ),
        "median_cluster_contamination_pct": float(
            cluster_metrics["ks2_contamination_pct"].median()
        ),
        "key_array_shapes": {
            "spike_times.npy": list(spike_times_samples.shape),
            "spike_clusters.npy": list(
                np.load(ks_dir / "spike_clusters.npy", mmap_mode="r").shape
            ),
            "templates.npy": list(
                np.load(ks_dir / "templates.npy", mmap_mode="r").shape
            ),
            "pc_features.npy": list(
                np.load(ks_dir / "pc_features.npy", mmap_mode="r").shape
            ),
            "cluster_waveforms.npy": list(cluster_waveforms.shape),
        },
        "notes": [
            "File meanings for Kilosort, IBL, and SpikeGLX outputs are inferred from standard naming conventions plus the measured array shapes.",
            "MATLAB v7.3/HDF5 files were identified but not fully traversed because h5py is not installed in the available environment.",
            "Parquet files in qMetrics were identified by filename and category but not column-inspected because pyarrow/fastparquet is not installed in the available environment.",
        ],
    }
    return summary, data


def plot_probe_geometry(channel_positions: np.ndarray, output_path: Path) -> None:
    width, height = 700, 1100
    img = Image.new("RGB", (width, height), color=(250, 250, 248))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    box = (90, 60, width - 60, height - 80)
    draw_axes_box(draw, box, "Probe Geometry", "x position", "depth / y position", font)

    x0, y0, x1, y1 = box
    xs = channel_positions[:, 0].astype(float)
    ys = channel_positions[:, 1].astype(float)
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())

    for x, y in zip(xs, ys):
        px = scale_value(float(x), xmin, xmax, x0 + 12, x1 - 12)
        py = scale_value(float(y), ymin, ymax, y0 + 12, y1 - 12)
        color = gradient_color(scale_value(float(y), ymin, ymax, 0.0, 1.0))
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color, outline=None)

    draw.text((x1 - 120, y1 - 18), "deeper", fill=(20, 20, 20), font=font)
    img.save(output_path)


def plot_session_timeline(
    spike_times_sec: np.ndarray,
    spike_depths: np.ndarray,
    spike_amps: np.ndarray,
    stim_times: np.ndarray,
    output_path: Path,
) -> None:
    width, height = 1400, 900
    img = Image.new("RGB", (width, height), color=(250, 250, 248))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    top_box = (80, 55, width - 50, 250)
    bottom_box = (80, 320, width - 50, height - 70)
    draw_axes_box(
        draw,
        top_box,
        "Spike Activity Over Time With Stimulus Overlay",
        "time (s)",
        "spike count",
        font,
    )
    draw_axes_box(
        draw,
        bottom_box,
        "Sampled Spikes by Depth",
        "time (s)",
        "depth",
        font,
    )

    duration = float(spike_times_sec[-1])
    hist_counts, hist_edges = np.histogram(spike_times_sec, bins=240)
    max_count = int(hist_counts.max())
    x0, y0, x1, y1 = top_box
    for left, right, count in zip(hist_edges[:-1], hist_edges[1:], hist_counts):
        px0 = scale_value(float(left), 0.0, duration, x0 + 8, x1 - 8)
        px1 = scale_value(float(right), 0.0, duration, x0 + 8, x1 - 8)
        py = scale_value(float(count), 0.0, float(max_count), y1 - 8, y0 + 16)
        draw.rectangle((px0, py, px1, y1 - 8), fill=(54, 90, 116))

    for stim_time in stim_times[::10]:
        px = scale_value(float(stim_time), 0.0, duration, x0 + 8, x1 - 8)
        draw.line((px, y0 + 8, px, y1 - 8), fill=(217, 95, 2), width=1)

    bx0, by0, bx1, by1 = bottom_box
    sample_n = min(40_000, spike_times_sec.shape[0])
    sample_idx = np.linspace(0, spike_times_sec.shape[0] - 1, sample_n, dtype=int)
    sampled_times = spike_times_sec[sample_idx]
    sampled_depths = spike_depths[sample_idx]
    sampled_amps = spike_amps[sample_idx]
    amp_min = float(np.log10(np.maximum(sampled_amps.min(), 1e-3)))
    amp_max = float(np.log10(np.maximum(sampled_amps.max(), 1e-3)))
    depth_min = float(sampled_depths.min())
    depth_max = float(sampled_depths.max())

    for spike_time, depth, amp in zip(sampled_times, sampled_depths, sampled_amps):
        px = scale_value(float(spike_time), 0.0, duration, bx0 + 8, bx1 - 8)
        py = scale_value(float(depth), depth_min, depth_max, by0 + 16, by1 - 8)
        color = gradient_color(
            scale_value(
                float(np.log10(max(float(amp), 1e-3))),
                amp_min,
                amp_max,
                0.0,
                1.0,
            )
        )
        draw.point((px, py), fill=color)

    for stim_time in stim_times[::10]:
        px = scale_value(float(stim_time), 0.0, duration, bx0 + 8, bx1 - 8)
        draw.line((px, by0 + 8, px, by1 - 8), fill=(217, 95, 2), width=1)

    img.save(output_path)


def plot_cluster_quality(cluster_info: pd.DataFrame, output_path: Path) -> None:
    width, height = 1600, 520
    img = Image.new("RGB", (width, height), color=(250, 250, 248))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    boxes = [
        (60, 55, 500, height - 55),
        (580, 55, 1020, height - 55),
        (1100, 55, width - 50, height - 55),
    ]
    draw_axes_box(draw, boxes[0], "Cluster Labels", "label", "count", font)
    draw_axes_box(draw, boxes[1], "Contamination Percent", "percent", "density", font)
    draw_axes_box(draw, boxes[2], "Cluster Quality Tradeoff", "firing rate (Hz)", "contamination percent", font)

    palette = {"good": (42, 157, 143), "mua": (231, 111, 81)}

    label_counts = cluster_info["group"].value_counts().sort_index()
    bx0, by0, bx1, by1 = boxes[0]
    categories = list(label_counts.index.astype(str))
    max_count = int(label_counts.max())
    bar_width = (bx1 - bx0 - 40) / max(len(categories), 1)
    for idx, category in enumerate(categories):
        count = int(label_counts[category])
        left = bx0 + 20 + idx * bar_width
        right = left + bar_width * 0.7
        top = scale_value(float(count), 0.0, float(max_count), by1 - 12, by0 + 20)
        draw.rectangle((left, top, right, by1 - 12), fill=palette.get(category, (80, 80, 80)))
        draw.text((left, by1 - 10), category, fill=(20, 20, 20), font=font)
        draw.text((left, top - 12), str(count), fill=(20, 20, 20), font=font)

    hx0, hy0, hx1, hy1 = boxes[1]
    bin_edges = np.linspace(
        0.0,
        float(cluster_info["ks2_contamination_pct"].max()),
        30,
    )
    hist_max = 1
    histograms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label in ["good", "mua"]:
        values = cluster_info.loc[
            cluster_info["group"] == label, "ks2_contamination_pct"
        ].dropna()
        histograms[label] = np.histogram(values, bins=bin_edges)
        hist_max = max(hist_max, int(histograms[label][0].max()))
    for label in ["good", "mua"]:
        hist, edges = histograms[label]
        last_point = None
        for left, right, count in zip(edges[:-1], edges[1:], hist):
            px = scale_value(float((left + right) / 2.0), 0.0, float(edges[-1]), hx0 + 8, hx1 - 8)
            py = scale_value(float(count), 0.0, float(hist_max), hy1 - 8, hy0 + 20)
            if last_point is not None:
                draw.line((last_point[0], last_point[1], px, py), fill=palette[label], width=2)
            last_point = (px, py)
        draw.text((hx0 + 10, hy0 + (0 if label == "good" else 14)), label, fill=palette[label], font=font)

    sx0, sy0, sx1, sy1 = boxes[2]
    rate_values = np.log10(np.maximum(cluster_info["firing_rate"].fillna(1e-3).to_numpy(), 1e-3))
    contam_values = cluster_info["ks2_contamination_pct"].fillna(0.0).to_numpy()
    x_min = float(rate_values.min())
    x_max = float(rate_values.max())
    y_min = 0.0
    y_max = float(contam_values.max())
    for (_, row), rate_value, contam_value in zip(
        cluster_info.iterrows(), rate_values, contam_values
    ):
        px = scale_value(rate_value, x_min, x_max, sx0 + 8, sx1 - 8)
        py = scale_value(float(contam_value), y_min, y_max, sy1 - 8, sy0 + 20)
        color = palette.get(row["group"], (80, 80, 80))
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color, outline=None)

    img.save(output_path)


def plot_waveform_examples(
    top_good: pd.DataFrame,
    cluster_waveforms: np.ndarray,
    cluster_depths: np.ndarray,
    output_path: Path,
    sample_rate_hz: float,
) -> None:
    width, height = 1400, 900
    img = Image.new("RGB", (width, height), color=(250, 250, 248))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text(
        (50, 20),
        "Example Waveforms From High-Count Good Units",
        fill=(20, 20, 20),
        font=font,
    )

    x_ms = np.arange(cluster_waveforms.shape[1]) / sample_rate_hz * 1000.0
    boxes: list[tuple[int, int, int, int]] = []
    for row_idx in range(2):
        for col_idx in range(3):
            left = 50 + col_idx * 440
            top = 60 + row_idx * 390
            boxes.append((left, top, left + 380, top + 300))

    for box, (_, row) in zip(boxes, top_good.iterrows()):
        draw_axes_box(draw, box, f"cluster {int(row['cluster_id'])}", "ms", "a.u.", font)
        x0, y0, x1, y1 = box
        cluster_id = int(row["cluster_id"])
        waveform_block = cluster_waveforms[cluster_id]
        best_local_channel = int(np.ptp(waveform_block, axis=0).argmax())
        waveform = waveform_block[:, best_local_channel]
        depth = float(cluster_depths[cluster_id])
        firing_rate = float(row["firing_rate"])
        draw.text(
            (x0 + 8, y0 + 8),
            f"depth={depth:.1f}, rate={firing_rate:.2f} Hz",
            fill=(20, 20, 20),
            font=font,
        )
        ymin = float(np.min(waveform))
        ymax = float(np.max(waveform))
        points = []
        for x_val, y_val in zip(x_ms, waveform):
            px = scale_value(float(x_val), float(x_ms.min()), float(x_ms.max()), x0 + 8, x1 - 8)
            py = scale_value(float(y_val), ymin, ymax, y1 - 8, y0 + 35)
            points.append((px, py))
        zero_y = scale_value(0.0, ymin, ymax, y1 - 8, y0 + 35)
        draw.line((x0 + 8, zero_y, x1 - 8, zero_y), fill=(150, 150, 150), width=1)
        draw.line(points, fill=(38, 70, 83), width=2)

    img.save(output_path)


def write_inventory_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    fieldnames = [
        "relative_path",
        "size_bytes",
        "size_human",
        "category",
        "description",
        "shape",
        "dtype",
        "rows",
        "columns",
        "extra",
        "file_id",
    ]
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    summary: dict[str, object],
    inventory_rows: list[dict[str, str]],
    output_dir: Path,
    report_path: Path,
) -> None:
    category_counts: defaultdict[str, int] = defaultdict(int)
    for row in inventory_rows:
        category_counts[row["category"]] += 1

    session_name = str(summary["session_name"])
    inventory_name = output_dir / f"{session_name}_file_inventory.csv"
    summary_name = output_dir / f"{session_name}_summary.json"
    probe_plot = output_dir / f"{session_name}_probe_geometry.png"
    timeline_plot = output_dir / f"{session_name}_session_timeline.png"
    quality_plot = output_dir / f"{session_name}_cluster_quality.png"
    waveform_plot = output_dir / f"{session_name}_waveform_examples.png"

    families = [
        ("raw_recording", "Raw SpikeGLX recording, compression header, and acquisition metadata."),
        ("stimulus", "Stimulus identity and onset timing tables."),
        ("kilosort_core", "Primary Kilosort sorting outputs and cluster tables."),
        ("phy_support", "Files cached specifically for Phy visualization."),
        ("ibl_export", "IBL-style renamed exports of spikes, clusters, templates, and QC tables."),
        ("quality_metrics", "qMetrics outputs and per-unit waveform assets."),
        ("prepared_analysis", "Prepared downstream MATLAB container for later analysis."),
    ]

    raw_files = [
        row["relative_path"]
        for row in inventory_rows
        if row["category"] == "raw_recording"
    ]

    key_files = raw_files + [
        "stimIDs.mat",
        "stimTimes.mat",
        "ks/spike_times.npy",
        "ks/spike_clusters.npy",
        "ks/templates.npy",
        "ks/channel_positions.npy",
        "ks/cluster_group.tsv",
        "ks/ibl_format/cluster_metrics.csv",
        "ks/ibl_format/spikes.times.npy",
        "ks/qMetrics/templates._bc_qMetrics.parquet",
        "ks/PreparedData.mat",
    ]
    inventory_lookup = {row["relative_path"]: row for row in inventory_rows}

    lines: list[str] = []
    lines.append(f"# Session Exploration: {session_name}")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append(
        f"- Recording created: `{summary['recording_created_at']}`"
    )
    lines.append(
        f"- Sample rate: `{summary['sample_rate_hz']}` Hz"
    )
    lines.append(
        f"- Duration: `{summary['recording_duration_sec_meta']:.2f}` s from metadata, `{summary['recording_duration_sec_spikes']:.2f}` s from last spike"
    )
    lines.append(
        f"- Channels saved: `{summary['saved_channels']}` total = `{summary['recorded_neural_channels']}` neural + `{summary['sync_channels']}` sync"
    )
    lines.append(
        f"- Raw size vs compressed size: `{summary['raw_file_size_human_from_meta']}` raw metadata size vs `{summary['compressed_file_size_human']}` .cbin on disk"
    )
    lines.append(
        f"- Spikes / clusters / stimuli: `{summary['num_spikes']}` spikes, `{summary['num_clusters']}` clusters, `{summary['num_stimuli']}` stimulus events"
    )
    lines.append(
        f"- Cluster labels: `{summary['cluster_label_counts']}`"
    )
    lines.append(
        f"- Median cluster firing rate: `{summary['median_cluster_firing_rate_hz']:.2f}` Hz; median contamination: `{summary['median_cluster_contamination_pct']:.2f}`%"
    )
    lines.append("")
    lines.append("## File Families")
    lines.append("")
    lines.append("| Category | Count | Meaning |")
    lines.append("| --- | ---: | --- |")
    for category, meaning in families:
        lines.append(
            f"| `{category}` | {category_counts.get(category, 0)} | {meaning} |"
        )
    lines.append("")
    lines.append("## Important Files")
    lines.append("")
    lines.append("| File | Category | What It Represents | Key Metadata |")
    lines.append("| --- | --- | --- | --- |")
    for rel in key_files:
        row = inventory_lookup.get(rel)
        if not row:
            continue
        key_meta = row["shape"] or row["extra"] or row["file_id"] or ""
        lines.append(
            f"| `{row['relative_path']}` | `{row['category']}` | {row['description']} | {key_meta} |"
        )
    lines.append("")
    lines.append("## Outputs Generated")
    lines.append("")
    lines.append(f"- Inventory CSV: `{inventory_name.name}`")
    lines.append(f"- Session summary JSON: `{summary_name.name}`")
    lines.append(f"- Probe geometry plot: `{probe_plot.name}`")
    lines.append(f"- Session timeline plot: `{timeline_plot.name}`")
    lines.append(f"- Cluster quality plot: `{quality_plot.name}`")
    lines.append(f"- Waveform examples plot: `{waveform_plot.name}`")
    lines.append("")
    lines.append("## Interpretation Notes")
    lines.append("")
    for note in summary["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    lines.append("## Suggested Next Step")
    lines.append("")
    lines.append(
        "- Re-run the same script on `AL032_2019-11-22` so you can compare the same file families and summary plots across the two sessions used by the UnitMatch demo."
    )
    lines.append("")

    report_path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    session_dir = args.session.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    session_name = session_dir.name
    inventory_rows = inventory_session(session_dir)
    summary, data = build_summary(session_dir)

    inventory_path = output_dir / f"{session_name}_file_inventory.csv"
    summary_path = output_dir / f"{session_name}_summary.json"
    report_path = output_dir / f"{session_name}_report.md"
    probe_plot = output_dir / f"{session_name}_probe_geometry.png"
    timeline_plot = output_dir / f"{session_name}_session_timeline.png"
    quality_plot = output_dir / f"{session_name}_cluster_quality.png"
    waveform_plot = output_dir / f"{session_name}_waveform_examples.png"

    write_inventory_csv(inventory_rows, inventory_path)
    summary_path.write_text(json.dumps(summary, indent=2))

    plot_probe_geometry(data["channel_positions"], probe_plot)
    plot_session_timeline(
        data["spike_times_sec"],
        data["spike_depths"],
        data["spike_amps"],
        data["stim_times"],
        timeline_plot,
    )
    plot_cluster_quality(data["cluster_info"], quality_plot)
    plot_waveform_examples(
        data["top_good"],
        data["cluster_waveforms"],
        data["cluster_depths"],
        waveform_plot,
        float(data["sample_rate_hz"]),
    )

    write_report(summary, inventory_rows, output_dir, report_path)

    print(f"Wrote report to {report_path}")
    print(f"Wrote inventory to {inventory_path}")
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote plots to {probe_plot}, {timeline_plot}, {quality_plot}, and {waveform_plot}")


if __name__ == "__main__":
    main()
