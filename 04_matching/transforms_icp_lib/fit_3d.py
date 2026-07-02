"""Closed-form 3D transformation solvers, all returning a 4×4 homogeneous matrix.

Convention: A is the anchor / target 3D point set (N, 3). B is the source /
moving 3D point set (N, 3). Each solver returns a dict with:
  family       : str
  H            : (4, 4) np.ndarray
  params       : dict (canonical params for the family)
  diagnostics  : dict (conditioning, singular values, etc.)
  apply        : callable B (M, 3) -> A_hat (M, 3)

No regression, no neural net, no Adam — only direct linear-algebra closed forms.
3D analogues of the 2D pipeline used in the canonical Transformer_localization
workspace; degrees of freedom per family:

  translation : 3
  rigid       : 6   (3 rotation + 3 translation)
  similarity  : 7   (rigid + 1 isotropic scale)
  affine      : 12  (3×3 + 3)
  projective  : 15  (4×4 minus 1 scale)

The projective fit needs ≥ 5 correspondences for a unique homography in 3D
(15 DOF / 3 equations per pair).
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _homog3(P: np.ndarray) -> np.ndarray:
    """(N, 3) -> (N, 4) homogeneous."""
    return np.concatenate([P, np.ones((P.shape[0], 1))], axis=1)


def apply_4x4(H: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Apply 4×4 homogeneous to (N, 3) points.

    Handles affine (last row [0, 0, 0, 1]) and projective (last row variable)
    by dividing by w. Used by every family for uniform application.
    """
    Ph = _homog3(P) @ H.T  # (N, 4)
    w = Ph[:, 3:4]
    w_safe = np.where(np.abs(w) < 1e-12, 1.0, w)
    return Ph[:, :3] / w_safe


# ---------------------------------------------------------------------------
# 1. Translation (closed form: t = mean(A) - mean(B))
# ---------------------------------------------------------------------------
def fit_translation(A: np.ndarray, B: np.ndarray) -> dict:
    a_bar = A.mean(axis=0)
    b_bar = B.mean(axis=0)
    t = a_bar - b_bar
    H = np.eye(4)
    H[:3, 3] = t
    return dict(
        family="translation",
        H=H,
        params=dict(tx=float(t[0]), ty=float(t[1]), tz=float(t[2])),
        apply=lambda P: P + t,
        diagnostics=dict(
            n_points=int(A.shape[0]),
            note="closed form: centroid difference",
        ),
    )


# ---------------------------------------------------------------------------
# 2. Rigid / Euclidean (closed form: 3D Kabsch / orthogonal Procrustes)
# ---------------------------------------------------------------------------
def fit_rigid(A: np.ndarray, B: np.ndarray) -> dict:
    a_bar = A.mean(axis=0)
    b_bar = B.mean(axis=0)
    Ac = A - a_bar
    Bc = B - b_bar

    M = Bc.T @ Ac  # (3, 3)
    U, S, Vt = np.linalg.svd(M)
    V = Vt.T
    d = float(np.sign(np.linalg.det(V @ U.T)))
    if d == 0.0:
        d = 1.0
    R = V @ np.diag([1.0, 1.0, d]) @ U.T  # (3, 3) with det = +1
    t = a_bar - R @ b_bar
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = t
    return dict(
        family="rigid",
        H=H,
        params=dict(R=R.tolist(), tx=float(t[0]), ty=float(t[1]), tz=float(t[2]),
                    reflection_corrected=bool(d < 0)),
        apply=lambda P: (R @ P.T).T + t,
        diagnostics=dict(
            n_points=int(A.shape[0]),
            singular_values=S.tolist(),
            sv_ratio=float(S[-1] / max(S[0], 1e-30)),
            reflection_corrected=bool(d < 0),
            note="closed form: 3D Kabsch SVD with reflection correction",
        ),
    )


# ---------------------------------------------------------------------------
# 3. Similarity / Umeyama (closed form: rigid + isotropic scale)
# ---------------------------------------------------------------------------
def fit_similarity(A: np.ndarray, B: np.ndarray) -> dict:
    a_bar = A.mean(axis=0)
    b_bar = B.mean(axis=0)
    Ac = A - a_bar
    Bc = B - b_bar
    n = A.shape[0]

    var_B = float((Bc ** 2).sum() / n)
    M = (Bc.T @ Ac) / n  # (3, 3)
    U, S, Vt = np.linalg.svd(M)
    V = Vt.T
    d = float(np.sign(np.linalg.det(V @ U.T)))
    if d == 0.0:
        d = 1.0
    D = np.diag([1.0, 1.0, d])
    R = V @ D @ U.T
    s = (1.0 if var_B <= 0
         else float(np.trace(D @ np.diag(S)) / var_B))
    t = a_bar - s * R @ b_bar
    H = np.eye(4)
    H[:3, :3] = s * R
    H[:3, 3] = t
    return dict(
        family="similarity",
        H=H,
        params=dict(R=R.tolist(),
                    tx=float(t[0]), ty=float(t[1]), tz=float(t[2]), s=s,
                    reflection_corrected=bool(d < 0)),
        apply=lambda P: s * (R @ P.T).T + t,
        diagnostics=dict(
            n_points=int(A.shape[0]),
            scale=s,
            singular_values=S.tolist(),
            var_B=var_B,
            reflection_corrected=bool(d < 0),
            note="closed form: 3D Umeyama similarity Procrustes",
        ),
    )


# ---------------------------------------------------------------------------
# 4. Affine 3D (closed form: lstsq on homogeneous 3×4 matrix)
# ---------------------------------------------------------------------------
def fit_affine(A: np.ndarray, B: np.ndarray) -> dict:
    Bh = _homog3(B)  # (N, 4)
    # Solve B_h @ X = A   where X is (4, 3). M = X.T is (3, 4).
    X, residuals, rank, sv = np.linalg.lstsq(Bh, A, rcond=None)
    M = X.T  # (3, 4)
    R3 = M[:, :3]
    t = M[:, 3]
    H = np.eye(4)
    H[:3, :] = M

    cond = float(np.linalg.cond(Bh))
    sv_min = float(sv[-1]) if len(sv) else 0.0
    sv_max = float(sv[0]) if len(sv) else 0.0
    return dict(
        family="affine",
        H=H,
        params=dict(A=R3.tolist(),
                    tx=float(t[0]), ty=float(t[1]), tz=float(t[2])),
        apply=lambda P: P @ R3.T + t,
        diagnostics=dict(
            n_points=int(A.shape[0]),
            cond_homogeneous=cond,
            sv_min=sv_min,
            sv_max=sv_max,
            rank=int(rank),
            note="closed form: linear least squares on homogeneous coords",
        ),
    )


# ---------------------------------------------------------------------------
# 5. Projective 3D / Homography (closed form: Hartley-normalized DLT)
# ---------------------------------------------------------------------------
def _hartley_normalize_3d(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Translate to centroid, scale to mean-distance sqrt(3). Returns
    (T, P_norm) where P_norm_h = T @ P_h."""
    centroid = P.mean(axis=0)
    Pc = P - centroid
    mean_dist = float(np.linalg.norm(Pc, axis=1).mean())
    scale = 1.0 if mean_dist < 1e-12 else float(np.sqrt(3.0) / mean_dist)
    T = np.eye(4)
    T[0, 0] = scale; T[1, 1] = scale; T[2, 2] = scale
    T[:3, 3] = -scale * centroid
    return T, scale * Pc


def fit_projective(A: np.ndarray, B: np.ndarray) -> dict:
    """3D homography via normalized DLT.

    Each correspondence contributes 3 rows to the constraint matrix; needs
    ≥ 5 correspondences for a unique homography (15 DOF after scale fix).

    The 4×4 H acts as:  λ a_h = H b_h, with  a_h = [ax, ay, az, 1]^T.
    Eliminating λ from the 4 component equations leaves 3 independent
    constraints per correspondence.
    """
    if A.shape[0] < 5:
        raise ValueError("projective3d needs at least 5 correspondences")

    Ta, A_n = _hartley_normalize_3d(A)
    Tb, B_n = _hartley_normalize_3d(B)
    n = A_n.shape[0]
    Bn_h = _homog3(B_n)  # (n, 4)

    # 3 rows per correspondence. With H flattened row-major as
    #   h = [h00 h01 h02 h03   h10 h11 h12 h13   h20 h21 h22 h23   h30 h31 h32 h33]^T
    # the constraints are (eliminating λ from λ a = H b):
    #   row 1 (x):  [-bi^T,    0^T,     0^T,    ax * bi^T]
    #   row 2 (y):  [   0^T, -bi^T,     0^T,    ay * bi^T]
    #   row 3 (z):  [   0^T,    0^T,  -bi^T,    az * bi^T]
    M = np.zeros((3 * n, 16))
    for i in range(n):
        bi = Bn_h[i]
        ax, ay, az = A_n[i]
        M[3 * i + 0,  0: 4] = -bi
        M[3 * i + 0, 12:16] =  ax * bi
        M[3 * i + 1,  4: 8] = -bi
        M[3 * i + 1, 12:16] =  ay * bi
        M[3 * i + 2,  8:12] = -bi
        M[3 * i + 2, 12:16] =  az * bi

    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    h = Vt[-1, :]
    H_n = h.reshape(4, 4)

    H = np.linalg.inv(Ta) @ H_n @ Tb
    if abs(H[3, 3]) > 1e-12:
        H = H / H[3, 3]

    sv_largest = float(S[0])
    sv_smallest = float(S[-1])
    sv_second_smallest = float(S[-2]) if len(S) >= 2 else 0.0
    null_gap = sv_second_smallest / max(sv_smallest, 1e-30)
    cond_M = sv_largest / max(sv_smallest, 1e-30)

    return dict(
        family="projective",
        H=H,
        params=dict(H=H.tolist()),
        apply=lambda P: apply_4x4(H, P),
        diagnostics=dict(
            n_points=int(A.shape[0]),
            sv_largest=sv_largest,
            sv_smallest=sv_smallest,
            sv_second_smallest=sv_second_smallest,
            null_space_gap=null_gap,
            cond_M=cond_M,
            note=("closed form: normalized DLT (Hartley) for 3D homography. "
                  "Well-conditioned iff null_space_gap >> 1 and rmse_after improves. "
                  "Coplanar/degenerate inputs collapse the null gap → flagged invalid."),
        ),
    )


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
SOLVERS = dict(
    translation=fit_translation,
    rigid=fit_rigid,
    similarity=fit_similarity,
    affine=fit_affine,
    projective=fit_projective,
)
FAMILIES = list(SOLVERS.keys())


def fit_all(A: np.ndarray, B: np.ndarray) -> dict[str, dict]:
    out = {}
    for f, solver in SOLVERS.items():
        if f == "projective" and A.shape[0] < 5:
            continue
        out[f] = solver(A, B)
    return out
