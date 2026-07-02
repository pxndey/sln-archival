"""Models for the channel-xy-aware Transformer_localization variant.

Adds transformer_rowcol_centroidxy on top of the rowcol baseline.
"""
from .transformer import TransformerRowCol10, TransformerRowColCentroidXY10


def build_model(name: str):
    if name == "transformer_rowcol":
        return TransformerRowCol10()
    if name == "transformer_rowcol_centroidxy":
        return TransformerRowColCentroidXY10()
    raise ValueError(f"unknown model: {name}")
