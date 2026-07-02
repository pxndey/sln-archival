# neurips/CLAUDE.md

Project-level instructions for Claude Code in the neurips/ directory.
Sourced from the auto-memory system at
`/home/ap7151/.claude/projects/-scratch-ap7151/memory/`.

This file is loaded into the system prompt when the cwd is in or under
`/scratch/ap7151/neurips/`. The rules below are absolute — violate
them and you waste compute / break things / annoy the user.

---

## Singularity / environment

### Always run Python through singularity, never bare metal
NEVER `python` or `python3` on the host — not in Bash tool calls, not in
sbatch scripts, not for quick probes. The conda env lives inside the
overlay. Bare Python silently misses all packages.

```bash
singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && python3 script.py"
```

- `:ro` for read-only (probe / run), `:rw` only if the script writes to the
  overlay.
- For plotly / other ad-hoc-installed packages, use the parallel
  `pytorch-plotly.ext3` overlay.

### Always `source /ext3/env.sh` first
Without it, the conda env inside the overlay isn't activated and `import
scipy` / `import spikeinterface` etc. fail silently. Put it at the top of
every `bash -c` block.

### Always pass `--nv` for GPU jobs
Any sbatch with `#SBATCH --gres=gpu:…` needs `singularity exec --nv …`.
Without it, the host NVIDIA drivers aren't bind-mounted, PyTorch sees
`cuda.is_available() = False`, KS4 falls back to CPU, and SLURM cancels
the job for low GPU util. Burned real hours on this.

### Drop `--fakeroot` for parallel singularity jobs
For sbatch jobs that spawn workers (multiprocessing, joblib, SI
`n_jobs > 1`), do NOT pass `--fakeroot`. The FUSE overlay mount remaps
UIDs and forked children inherit FDs that the parent-FUSE daemon can't
service → `BrokenProcessPool`.

Also pass `mp_context="spawn"` to SI's job_kwargs for any
`detect_peaks` / `run_node_pipeline` / preprocessing call with
`n_jobs > 1`. Some SI nodes default to fork even when other calls use
spawn.

### Don't run inline Python heredocs in singularity
For anything more than ~3 lines, write a `.py` file + sbatch wrapper.
Heredoc inline code has shell-escaping landmines and is hard to review.

---

## SLURM / HPC

### Account: `torch_pr_60_general`
`torch_pr_60_tandon_general` is **not a valid account** on this cluster.
Every sbatch — GPU and CPU — uses `#SBATCH --account=torch_pr_60_general`.

### `slurm_logs/`, not `logs/`
Every sbatch sets:
```
#SBATCH --output=/scratch/ap7151/<project>/slurm_logs/<jobname>_%j.out
#SBATCH --error =/scratch/ap7151/<project>/slurm_logs/<jobname>_%j.err
```
For neurips/, use `/scratch/ap7151/slurm_logs/<jobname>_%j.{out,err}`.
`mkdir -p` the directory before the singularity exec call.

### Never use `watch` (or tight polling loops) on HPC
HPC admins have explicitly complained. `watch -n N` re-runs every
seconds and hammers the scheduler / shared FS. Same applies to
`while true; do ...; sleep 2; done` and `for i in $(seq 1 100)…`.
For status updates, use one-shot `sacct` / `squeue` / `ls -la`. For
autonomous check-ins, use `ScheduleWakeup` with minute-scale delays.

### NYU Greene auto-kills GPU jobs sustaining <50% GPU util for 2 hours
- Threshold is **50%**, not 30% (earlier guess was wrong).
- The user gets a "low GPU usage for 2 hours" warning email before the
  kill. SLURM cancellation reason is misleading (often "Dependency").
- Mitigations:
  - Bigger model (d_model 128 → 256/384, more layers).
  - Bigger batch + drop per-batch CPU↔GPU sync (`.item()` / `.cpu()`).
  - `torch.compile` for graph fusion.
  - Switch to a smaller GPU class (RTX 8000 / V100) for tiny models.
  - Add `--signal=USR1@60` checkpoint trap so a kill at 2 h doesn't
    lose the run; combine with a `--resume` flag in the trainer.

---

## Plotting

### `dpi=800` everywhere
Every `fig.savefig(...)` / `plt.savefig(...)` saves with `dpi=800`.
Publication-quality output is the default.

### All plotting code lives in `<project>/code/plots/`
Within a project (e.g. `05_proposed/code/`), every plotting script goes under
`code/plots/` as a single-purpose Python file (one plot = one file). Outputs
land in `<project>/figs/<run-name>/<plot-name>.png`. The trainer / compare
scripts stay focused on training and evaluation; plots are separate.

### Default plot SLURM resources: lightweight CPU
For plots that just read .npz / H5 fields and call matplotlib, default to:
`--account=torch_pr_62_general --partition=cpu_short --nodes=1 --mem=8G`.
GPU + 64 GB is reserved for **heavy plots only** — those that run a model
forward pass over the full spike set (e.g. `raster_top_bottom.py` does a
~2.3 M-spike SLN forward, so it goes on `--partition=h100_tandon
--account=torch_pr_62_tandon_priority --gres=gpu:1 --mem=64G`).

In `05_proposed/code/sbatch/`: use `plot.sbatch` for the light default,
`plot_gpu.sbatch` for the heavy variant.

### Run plain plots inline via singularity, not sbatch
For pure matplotlib / PIL / numpy plotting that finishes in <20 min,
just run inline through singularity. sbatch is overkill for a quick
plot.

```bash
singularity exec --overlay /scratch/${USER}/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && python plot_thing.py"
```

Use sbatch when you genuinely need the resources (multi-GB raw data
loads, multi-shank passes, expected runtime > 20 min).

### Plot outputs go to `99_figures/<stage>/<figtype>/`
Every figure across the pipeline lives under
`/scratch/ap7151/neurips/99_figures/<stage>/<figtype>/<name>.{png,html}`.
Stage names are the new tree minus the numeric prefix
(`build-h5`, `learn-localization`, `learn-transform`, etc.). No figures
inside `runs/<…>` anymore.

---

## Pipeline-specific

### Layout: numbered single-purpose stages
```
neurips/
  00_raw / 01_extracted / 02_ks / 03_localized / 04_bombcell /
  05_dant / 06_build-h5 / 07_learn-localization / 08_learn-transform /
  99_figures /
```
Each stage has its own `code/` + `README.md` + SLURM entrypoint.

### Drift correction
The canonical pipeline uses **only KS4's internal drift correction**
(`nblocks=1` in `02_ks/code/config.py::KS4_SETTINGS`). No DREDge, no
within-session affine fits. Cross-session drift is handled later by
`08_learn-transform` (pairwise transforms with NN supervision from
matched DANT clusters).

If you see legacy code or comments referencing DREDge or
`drift/bin_and_fit.py`, that's a removed branch — see commit
`9f44205` for the pre-removal snapshot if you need to recover it.

### Never read /scratch/am15577/
Off-limits for new pipeline work. The user is building their own pipeline
from scratch and wants no cross-contamination with am15577's choices.
Don't `Explore` / `grep` / `Read` anything under `/scratch/am15577/`.
If a legacy AL032 manifest path points there, treat it as a consumed
artifact — don't read its source.

If you genuinely need context ("what did they do for X?"), ASK the user
instead of peeking. (The user has occasionally lifted this rule
explicitly for narrow purposes — only when they say so.)

### `AL032_2019-11-21` mtscomp corruption
Chunk #1769 is corrupt. Every stage's config has
`SESSION_SAFE_END_SAMPLE = {"AL032_2019-11-21": 52_800_000}` and clips
the recording before it hits that chunk. Don't remove the clip without
re-verifying.

---

## Code quality

### Read source before changing esoteric library APIs
Before editing any pyDANT / SpikeInterface / UnitMatch parameter,
settings dict key, or function call: READ the source code (grep the
installed package path inside the overlay) or fetch the docs. Do NOT
infer correct API shape from "this looks inconsistent" pattern-matching.

Burned a job submission once by flattening pyDANT's
`motionEstimation.features` from `[["Waveform","ISI","AutoCorr"]]` to
`["Waveform","ISI","AutoCorr"]` because the nested list "looked wrong".
It was correct — pyDANT iterates `features[i]` and passes each element
as a list. Flattening made it iterate the string `"Waveform"`
character-by-character → crash.

### Comment WHY, not WHAT
Default to no comments. Add only when the WHY is non-obvious:
hidden constraint, subtle invariant, workaround for a specific bug,
behavior that would surprise a reader. Identifiers should already say
WHAT the code does. Don't reference the current task / fix / callers
("used by X", "added for Y") — those belong in the PR description.

### One commit per coherent change
Don't bundle "did the refactor + fixed an unrelated bug + added a new
feature" into one commit. Snapshot before destructive operations
(see `9f44205 Snapshot before drift cleanup` for a precedent).

---

## Where the auto-memory actually lives

The canonical store is at:
```
/home/ap7151/.claude/projects/-scratch-ap7151/memory/
  ├── MEMORY.md               (one-line index)
  ├── feedback_*.md           (rules — what's reproduced here)
  ├── user_*.md               (info about the user)
  ├── project_*.md            (project facts)
  └── reference_*.md          (pointers to external systems)
```

This `CLAUDE.md` is a synced snapshot for project-level visibility
(loaded by the harness whenever cwd is under `/scratch/ap7151/neurips/`).
The auto-memory at the canonical path takes precedence — if there's a
mismatch, the per-file entries there are authoritative.
