"""
Build dense (n_sessions, max_cluster_id+1) lookup tables for the three
UnitMatch ID flavors:

  - `uid_table[s][k]` — per-cluster unit-index from `ClusInfo.original_ids`
  - `lib_table[s][k]` — `UID Liberal 1` from MatchTable.csv
  - `con_table[s][k]` — `UID Conservative 1` from MatchTable.csv

A `(session, ks_cluster_id)` not present in the source files maps to `-1`.

Sources:
  - ClusInfo.pickle  : dict with `session_id`, `original_ids`, `session_names`
                        (session_id is 0-indexed; original_ids is per-unit KS id)
  - MatchTable.csv   : `RecSes 1` is 1-indexed; we shift to 0-indexed
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def _to_int(x) -> int:
    a = np.asarray(x).reshape(-1)
    return int(a[0]) if a.size else -1


def _to_str(x) -> str:
    a = np.asarray(x).reshape(-1)
    return str(a[0]) if a.size else ""


def build_lookup(clusinfo_path: Path, matchtable_path: Path) -> dict:
    with open(clusinfo_path, "rb") as f:
        ci = pickle.load(f)

    sess_names = [_to_str(s) for s in ci["session_names"]]
    sess_idx_of = {name: i for i, name in enumerate(sess_names)}
    n_sess = len(sess_names)

    sess_id  = np.asarray(ci["session_id"]).reshape(-1).astype(np.int64)
    orig_ids = np.asarray([_to_int(x) for x in ci["original_ids"]], dtype=np.int64)
    n_units  = len(orig_ids)
    assert n_units == len(sess_id), \
        f"sess_id ({len(sess_id)}) != original_ids ({n_units})"

    max_k = int(orig_ids.max()) + 1

    uid_table = np.full((n_sess, max_k), -1, dtype=np.int64)
    uid_table[sess_id, orig_ids] = np.arange(n_units, dtype=np.int64)

    mt = pd.read_csv(
        matchtable_path,
        usecols=["RecSes 1", "ID1", "UID Liberal 1", "UID Conservative 1"],
    )
    mt = mt.drop_duplicates(subset=["RecSes 1", "ID1"]).reset_index(drop=True)

    s_idx = mt["RecSes 1"].to_numpy(dtype=np.int64) - 1   # MatchTable is 1-indexed
    k     = mt["ID1"].to_numpy(dtype=np.int64)
    in_range = (s_idx >= 0) & (s_idx < n_sess) & (k >= 0) & (k < max_k)

    lib_table = np.full((n_sess, max_k), -1, dtype=np.int64)
    con_table = np.full((n_sess, max_k), -1, dtype=np.int64)
    lib_table[s_idx[in_range], k[in_range]] = mt.loc[in_range, "UID Liberal 1"].to_numpy()
    con_table[s_idx[in_range], k[in_range]] = mt.loc[in_range, "UID Conservative 1"].to_numpy()

    return dict(
        session_names = sess_names,
        sess_idx_of   = sess_idx_of,
        uid_table     = uid_table,
        lib_table     = lib_table,
        con_table     = con_table,
        max_k         = max_k,
    )


def lookup_triplets(lookup: dict, session: str, ks_ids: np.ndarray):
    """Return (uid, uid_liberal, uid_conservative) per spike — int64 with -1 for unassigned."""
    ks_ids = np.asarray(ks_ids, dtype=np.int64)
    N = len(ks_ids)

    uid = np.full(N, -1, dtype=np.int64)
    lib = np.full(N, -1, dtype=np.int64)
    con = np.full(N, -1, dtype=np.int64)

    if session not in lookup["sess_idx_of"]:
        return uid, lib, con

    s   = lookup["sess_idx_of"][session]
    ok  = (ks_ids >= 0) & (ks_ids < lookup["max_k"])
    uid[ok] = lookup["uid_table"][s, ks_ids[ok]]
    lib[ok] = lookup["lib_table"][s, ks_ids[ok]]
    con[ok] = lookup["con_table"][s, ks_ids[ok]]
    return uid, lib, con
