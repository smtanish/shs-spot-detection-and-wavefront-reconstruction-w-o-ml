import numpy as np
from scipy.spatial.distance import cdist


def build_reference_grid(centroids, neighbor_factor=1.5):
    """
    Build a canonical reference grid from strict IP spots.
    Only removes grossly isolated outliers.
    """

    pts = np.asarray(centroids)
    if len(pts) < 4:
        raise ValueError("Not enough centroids")

    D = cdist(pts, pts)
    np.fill_diagonal(D, np.inf)
    spacing = np.median(np.min(D, axis=1))

    neighbor_thresh = neighbor_factor * spacing
    neighbor_count = np.sum(D < neighbor_thresh, axis=1)

    keep = neighbor_count >= 2   # must have at least 2 neighbors
    ref_pts = pts[keep]

    idx = np.lexsort((ref_pts[:,0], ref_pts[:,1]))
    ref_pts = ref_pts[idx]

    return ref_pts
