import cv2
import numpy as np

def radial_compensate(img, max_gain=4.5, nbins=80):

    h, w = img.shape
    cy, cx = h // 2, w // 2

    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx)**2 + (Y - cy)**2)
    r_norm = r / r.max()

    bins = np.linspace(0.0, 1.0, nbins + 1)
    profile = np.zeros(nbins, dtype=np.float32)

    for i in range(nbins):
        m = (r_norm >= bins[i]) & (r_norm < bins[i + 1])
        if np.any(m):
            profile[i] = np.median(img[m])
        elif i > 0:
            profile[i] = profile[i - 1]
        else:
            profile[i] = 1.0

    profile = cv2.blur(profile.reshape(-1, 1), (5, 1)).ravel()
    profile = np.maximum(profile, 1e-4)

    gain = profile.max() / profile
    gain = np.clip(gain, 1.0, max_gain)

    gain_img = np.interp(
        r_norm.ravel(),
        0.5 * (bins[:-1] + bins[1:]),
        gain
    ).reshape(h, w)

    compensated = np.clip(img * gain_img, 0.0, 1.0)
    return compensated

def detect_spots(
    img,
    min_area_strict=6,
    loose_area_factor=0.5,
    blur_ksize=5,
):

    imgf = img.astype(np.float32) / 255.0

    comp = radial_compensate(imgf)

    blur = cv2.GaussianBlur(
        (comp * 255).astype(np.uint8),
        (blur_ksize, blur_ksize),
        0
    )

    _, th = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN,  kernel, iterations=1)

    num, labels, stats, cents = cv2.connectedComponentsWithStats(
        th, connectivity=8
    )
    
    strict = []
    loose = []

    min_area_loose = max(1, int(min_area_strict * loose_area_factor))

    for i in range(1, num):  # skip background
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = cents[i]

        if area >= min_area_loose:
            loose.append((cx, cy))

            if area >= min_area_strict:
                strict.append((cx, cy))

    centroids_strict = np.array(strict, dtype=np.float32)
    centroids_loose  = np.array(loose,  dtype=np.float32)

    debug = {
        "normalized": imgf,
        "compensated": comp,
        "blur": blur,
        "binary": th,
    }

    return centroids_strict, centroids_loose, debug
