import numpy as np
from scipy.spatial.distance import cdist


def recover_missing_spots(
    ref_pts,
    matched_ref,
    matched_ia,
    ia_loose,
    max_radius_factor=0.6,
    min_neighbors=3,
):

    if len(matched_ref) < min_neighbors or len(ia_loose) == 0:
        return np.empty((0, 2)), np.empty((0, 2))

    D = cdist(ref_pts, ref_pts)
    np.fill_diagonal(D, np.inf)
    spacing = np.median(np.min(D, axis=1))
    max_radius = max_radius_factor * spacing

    recovered_ref = []
    recovered_ia = []

    unmatched_mask = ~np.isin(ref_pts, matched_ref).all(axis=1)
    unmatched_refs = ref_pts[unmatched_mask]

    for ref in unmatched_refs:
        d = np.linalg.norm(matched_ref - ref, axis=1)
        nn_idx = np.argsort(d)[:min_neighbors]

        if len(nn_idx) < min_neighbors:
            continue

        disp_est = np.median(
            matched_ia[nn_idx] - matched_ref[nn_idx],
            axis=0,
        )

        predicted = ref + disp_est

        d_loose = np.linalg.norm(ia_loose - predicted, axis=1)
        j = np.argmin(d_loose)

        if d_loose[j] <= max_radius:
            recovered_ref.append(ref)
            recovered_ia.append(ia_loose[j])

    if len(recovered_ref) == 0:
        return np.empty((0, 2)), np.empty((0, 2))

    return np.asarray(recovered_ref), np.asarray(recovered_ia)
