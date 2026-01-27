import cv2
import matplotlib.pyplot as plt
import numpy as np

from spot_detect import detect_spots
from reference_grid import build_reference_grid
from spot_match import match_spots_hungarian
from spot_recover import recover_missing_spots
from regularized_slopes import (
    load_canonical_reference_grid,
    slot_observed_displacements,
    solve_regularized_displacement,
)

INCLUDE_DIM_SPOTS = False
ENABLE_DOG_FILTER = True

ip_path = r"C:\Users\tanis\Desktop\unetcnnoffline\actualshs\IP\IP_0001.jpg"
ia_path = r"C:\Users\tanis\Desktop\unetcnnoffline\actualshs\IA\IA_0001.jpg"


def apply_radial_gain(img, center=None, max_gain=2.5, power=2):
    h, w = img.shape
    y, x = np.indices((h, w))

    if center is None:
        cx, cy = w / 2, h / 2
    else:
        cx, cy = center

    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_norm = r / r.max()

    gain = 1 + (max_gain - 1) * (r_norm ** power)
    gain = np.clip(gain, 1.0, max_gain)

    out = img.astype(np.float32) * gain
    out = np.clip(out, 0, 255)

    return out.astype(np.uint8)


def enhance_spots_dog(img, sigma_small=1.2, sigma_large=3.0):
    blur_small = cv2.GaussianBlur(img, (0, 0), sigma_small)
    blur_large = cv2.GaussianBlur(img, (0, 0), sigma_large)

    dog = blur_small.astype(np.float32) - blur_large.astype(np.float32)
    dog = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX)

    return dog.astype(np.uint8)


ip_img = cv2.imread(ip_path, cv2.IMREAD_GRAYSCALE)
ia_img = cv2.imread(ia_path, cv2.IMREAD_GRAYSCALE)

assert ip_img is not None, f"Failed to load IP image: {ip_path}"
assert ia_img is not None, f"Failed to load IA image: {ia_path}"


ip_strict, ip_loose, _ = detect_spots(ip_img)

ia_img_proc = ia_img.copy()
ia_img_proc = apply_radial_gain(ia_img_proc)

if ENABLE_DOG_FILTER:
    ia_img_proc = enhance_spots_dog(ia_img_proc)

ia_strict, ia_loose, _ = detect_spots(ia_img_proc)


plt.figure(figsize=(6, 6))
plt.imshow(ip_img, cmap="gray")
plt.scatter(ip_loose[:, 0], ip_loose[:, 1], s=10, c="yellow", label="loose")
plt.scatter(ip_strict[:, 0], ip_strict[:, 1], s=20, c="lime", label="strict")
plt.legend()
plt.title("Step 1: Spot detection sanity check (IP)")
plt.axis("off")
plt.show()


assert len(ip_strict) > 0, "No strict IP spots detected — cannot build grid"

ref_pts = build_reference_grid(ip_strict)

plt.figure(figsize=(6, 6))
plt.imshow(ip_img, cmap="gray")
plt.scatter(ref_pts[:, 0], ref_pts[:, 1], c="lime", s=20)
plt.title("Step 2: Reference grid (IP)")
plt.axis("off")
plt.show()


matched_ref, matched_ia, _ = match_spots_hungarian(
    ref_pts,
    ia_strict,
    max_dist_factor=0.6,
)


if INCLUDE_DIM_SPOTS:
    rec_ref, rec_ia = recover_missing_spots(
        ref_pts,
        matched_ref,
        matched_ia,
        ia_loose,
    )

    if len(rec_ref) > 0:
        all_ref = np.vstack([matched_ref, rec_ref])
        all_ia = np.vstack([matched_ia, rec_ia])
    else:
        all_ref = matched_ref
        all_ia = matched_ia
else:
    rec_ref = np.empty((0, 2))
    all_ref = matched_ref
    all_ia = matched_ia


plt.figure(figsize=(6, 6))
plt.imshow(ip_img, cmap="gray")

plt.scatter(
    matched_ref[:, 0],
    matched_ref[:, 1],
    s=45,
    c="lime",
    label="IP (strict)",
)

if INCLUDE_DIM_SPOTS and len(rec_ref) > 0:
    plt.scatter(
        rec_ref[:, 0],
        rec_ref[:, 1],
        s=45,
        c="cyan",
        label="IP (recovered)",
    )

plt.scatter(
    all_ia[:, 0],
    all_ia[:, 1],
    s=14,
    c="red",
    label="IA (matched)",
)

plt.title("Step 4: IP–IA correspondence (optional recovery)")
plt.legend(loc="upper right")
plt.axis("off")
plt.show()

ref_canon, grid_idx, grid_shape = load_canonical_reference_grid()

D_obs, W_obs = slot_observed_displacements(
    ref_canon,
    grid_idx,
    matched_ref,
    matched_ia,
    rec_ref,
    rec_ia,
)

D_full = solve_regularized_displacement(
    D_obs,
    W_obs,
    grid_idx,
    grid_shape,
    lam=0.1,
)


print("Measured (strict):", np.sum(W_obs == 1.0))
print("Measured (recovered):", np.sum(W_obs == 0.5))
print("Inferred (unobserved):", np.sum(W_obs == 0.0))
print("D_full finite:", np.all(np.isfinite(D_full)))
print("D_full range:", D_full.min(), D_full.max())
