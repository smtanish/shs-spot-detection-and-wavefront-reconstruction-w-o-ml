import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment


def match_spots_hungarian(
    ref_pts,
    ia_pts,
    max_dist_factor=0.6,
):

    if len(ref_pts) < 2 or len(ia_pts) < 2:
        return (
            np.empty((0, 2)),
            np.empty((0, 2)),
            np.empty((0, 2)),
        )

    d = cdist(ref_pts, ref_pts)
    np.fill_diagonal(d, np.inf)
    median_spacing = np.median(np.min(d, axis=1))

    max_dist = max_dist_factor * median_spacing

    cost = cdist(ref_pts, ia_pts)

    r_idx, c_idx = linear_sum_assignment(cost)

    valid = cost[r_idx, c_idx] <= max_dist

    matched_ref = ref_pts[r_idx[valid]]
    matched_ia  = ia_pts[c_idx[valid]]

    displacements = matched_ia - matched_ref

    return matched_ref, matched_ia, displacements
