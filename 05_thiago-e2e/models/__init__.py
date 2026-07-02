"""Re-exports the vendored TransformerRowColCentroidXY10 (see localization_model/).

The vendored transformer.py does `import config as cfg`, so it picks up the
sibling 05_thiago-e2e/config.py (cwd is on sys.path when train.py runs from
this directory). config.py defines INPUT_ROWS=5, INPUT_COLS=2, INPUT_TIME=90,
INPUT_CHANNELS=10 — same constants the transformer was originally trained with.
"""
from localization_model import (
    TransformerRowCol10,
    TransformerRowColCentroidXY10,
)


def build_model(name: str):
    if name == "transformer_rowcol_centroidxy":
        return TransformerRowColCentroidXY10()
    if name == "transformer_rowcol":
        return TransformerRowCol10()
    raise ValueError(f"unknown model name: {name}")
