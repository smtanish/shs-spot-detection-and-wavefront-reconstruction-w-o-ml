import cv2
import numpy as np

from spot_detect import detect_spots
from reference_grid import build_reference_grid


PERFECT_IP_PATH = (
    r"C:\Users\tanis\Desktop\unetcnnoffline\perfectspots\IP\IP_0001.png"
)


def load_canonical_reference_grid(row_tol_factor=0.4):
    img = cv2.imread(PERFECT_IP_PATH, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(
            f"Could not load perfect IP image: {PERFECT_IP_PATH}"
        )

    strict_pts, _, _ = detect_spots(img)
    if len(strict_pts) == 0:
        raise RuntimeError("No spots detected in perfect IP image.")

    ref_pts = build_reference_grid(strict_pts)

    ys = ref_pts[:, 1]
    D = np.abs(ys[:, None] - ys[None, :])
    np.fill_diagonal(D, np.inf)

    nearest_dy = np.min(D, axis=1)
    median_row_spacing = np.median(nearest_dy)

    row_tol = row_tol_factor * median_row_spacing

    rows = []
    current_row = [0]

    for i in range(1, len(ref_pts)):
        if abs(ref_pts[i, 1] - ref_pts[current_row[-1], 1]) < row_tol:
            current_row.append(i)
        else:
            rows.append(current_row)
            current_row = [i]
    rows.append(current_row)

    grid_idx = np.zeros((len(ref_pts), 2), dtype=int)

    for r, row_inds in enumerate(rows):
        xs = ref_pts[row_inds, 0]
        col_order = np.argsort(xs)
        for c, idx in enumerate(np.array(row_inds)[col_order]):
            grid_idx[idx] = (r, c)

    grid_shape = (len(rows), max(len(r) for r in rows))

    return ref_pts, grid_idx, grid_shape


def slot_observed_displacements(
    ref_pts,
    grid_idx,
    matched_ref,
    matched_ia,
    rec_ref=None,
    rec_ia=None,
    w_strict=1.0,
    w_recovered=0.5,
):
    N = len(ref_pts)
    D_obs = np.zeros((N, 2), dtype=np.float32)
    W_obs = np.zeros(N, dtype=np.float32)

    ref_key = {tuple(p): i for i, p in enumerate(ref_pts)}

    for p_ref, p_ia in zip(matched_ref, matched_ia):
        key = tuple(p_ref)
        if key in ref_key:
            i = ref_key[key]
            D_obs[i] = p_ia - p_ref
            W_obs[i] = w_strict

    if rec_ref is not None and rec_ia is not None:
        for p_ref, p_ia in zip(rec_ref, rec_ia):
            key = tuple(p_ref)
            if key in ref_key:
                i = ref_key[key]
                if W_obs[i] == 0:
                    D_obs[i] = p_ia - p_ref
                    W_obs[i] = w_recovered

    return D_obs, W_obs

import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_grid_laplacian(grid_idx, grid_shape):
    rows, cols = grid_shape
    N = len(grid_idx)

    index_map = {}
    for i, (r, c) in enumerate(grid_idx):
        index_map[(r, c)] = i

    data = []
    row_ind = []
    col_ind = []

    for i, (r, c) in enumerate(grid_idx):
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nbr = (r + dr, c + dc)
            if nbr in index_map:
                neighbors.append(index_map[nbr])

        row_ind.append(i)
        col_ind.append(i)
        data.append(len(neighbors))

        for j in neighbors:
            row_ind.append(i)
            col_ind.append(j)
            data.append(-1)

    L = sp.csr_matrix((data, (row_ind, col_ind)), shape=(N, N))
    return L


def solve_regularized_displacement(
    D_obs,
    W_obs,
    grid_idx,
    grid_shape,
    lam=0.1,
):
    N = len(W_obs)

    W = sp.diags(W_obs, 0)
    L = build_grid_laplacian(grid_idx, grid_shape)

    A = W + lam * L

    Dx = spla.spsolve(A, W @ D_obs[:, 0])
    Dy = spla.spsolve(A, W @ D_obs[:, 1])

    D_full = np.stack([Dx, Dy], axis=1)

    return D_full

if __name__ == "__main__":
    ref_pts, grid_idx, grid_shape = load_canonical_reference_grid()
    print("Canonical reference grid loaded (auto-scaled).")
    print(f"Grid shape (rows, cols): {grid_shape}")
    print(f"Total grid points: {len(ref_pts)}")
    assert len(ref_pts) == len(grid_idx)
