"""Pickle-survivable SI / dartsort compat shim.

Auto-imported by Python at every interpreter startup when this directory is
on PYTHONPATH (Python's `site.py` looks for `sitecustomize` in sys.path).
That includes ProcessPoolExecutor workers spawned by dartsort's peeler, so
the alias survives the pickle round-trip — unlike a runtime monkey-patch
applied in the parent only.

What it does: SI 0.104 renamed BaseRecording._recording_segments → _segments.
dartsort 0.1.1 still references the old name (peel_base.py:293). Add a
property alias on the class so both names resolve.

Idempotent. Silent on failure (so non-iblsorter Python invocations under the
same PYTHONPATH don't break).
"""
try:
    from spikeinterface.core.baserecording import BaseRecording
    if not hasattr(BaseRecording, "_recording_segments"):
        BaseRecording._recording_segments = property(lambda self: self._segments)
except Exception:
    pass
