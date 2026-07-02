"""Manual (no-KS) detect-driven pipeline for the 12 AL032 sessions.

Mirrors the extra-motion pipeline philosophy — SI's `detect_peaks` produces
the spike list, no UnitMatch — but reads AL032's mtscomp `.cbin` recordings
via the IBL reader. SI native NPx 2.0 4-shank geometry is used (no KS-frame
override), so localizations live in the IBL frame, not the KS frame.
"""
