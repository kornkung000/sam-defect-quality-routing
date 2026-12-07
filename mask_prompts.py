"""Unified domain-adaptive, shape-aware prompt discovery and deterministic mask auditing."""
from __future__ import annotations

import cv2
import numpy as np

MASK_PIPELINE_VERSION = 2


def _clipped_ring_mask(height, width, box=None, frac=0.10):
    """Build an inner perimeter ring inside box while skipping outer image-clipped edges."""
    if box is None:
        bx1, by1, bx2, by2 = 0, 0, width, height
        clipped = (False, False, False, False)
    else:
        bx1, by1, bx2, by2 = [int(v) for v in box]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(width, bx2), min(height, by2)
        clipped = (bx1 <= 2, by1 <= 2, bx2 >= width - 2, by2 >= height - 2)
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    ring = np.zeros((height, width), bool)
    rb = max(3, int(min(bw, bh) * frac))
    c_l, c_t, c_r, c_b = clipped
    if not c_t:
        ring[by1:min(by2, by1 + rb), bx1:bx2] = True
    if not c_b:
        ring[max(by1, by2 - rb):by2, bx1:bx2] = True
    if not c_l:
        ring[by1:by2, bx1:min(bx2, bx1 + rb)] = True
    if not c_r:
        ring[by1:by2, max(bx1, bx2 - rb):bx2] = True
    if not ring.any():
        ring[by1:min(by2, by1 + rb), bx1:bx2] = True
        ring[max(by1, by2 - rb):by2, bx1:bx2] = True
        ring[by1:by2, bx1:min(bx2, bx1 + rb)] = True
        ring[by1:by2, max(bx1, bx2 - rb):bx2] = True
    return ring


def _snap_point_to_mask(mask_u8, px, py):
    """Return (x, y) guaranteed to lie inside mask_u8 (> 0), snapping to nearest foreground pixel if outside."""
    h, w = mask_u8.shape[:2]
    ix = int(np.clip(round(px), 0, w - 1))
    iy = int(np.clip(round(py), 0, h - 1))
    if mask_u8[iy, ix] > 0:
        return float(ix), float(iy)
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return float(ix), float(iy)
    d2 = (xs - px) ** 2 + (ys - py) ** 2
    idx = int(np.argmin(d2))
    return float(xs[idx]), float(ys[idx])


def _skeletonize_binary(mask_u8):
    """Compute discrete medial-axis skeleton strictly inside foreground mask_u8 via morphological thinning."""
    fg = (mask_u8 > 0).astype(np.uint8)
    ys, xs = np.where(fg > 0)
    if len(xs) == 0:
        return np.zeros_like(fg, dtype=bool)
    x0, x1 = max(0, int(xs.min()) - 2), min(fg.shape[1], int(xs.max()) + 3)
    y0, y1 = max(0, int(ys.min()) - 2), min(fg.shape[0], int(ys.max()) + 3)
    crop_orig = (fg[y0:y1, x0:x1] * 255).astype(np.uint8)
    work = crop_orig.copy()
    skel = np.zeros_like(crop_orig)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    max_iters = max(16, max(crop_orig.shape))
    for _ in range(max_iters):
        eroded = cv2.erode(work, elem)
        opened = cv2.dilate(eroded, elem)
        ridge = cv2.subtract(work, opened)
        skel = cv2.bitwise_or(skel, ridge)
        work = eroded
        if cv2.countNonZero(work) == 0:
            break
    skel_inside = (skel > 0) & (crop_orig > 0)
    if not skel_inside.any():
        skel_inside = crop_orig > 0
    out = np.zeros_like(fg, dtype=bool)
    out[y0:y1, x0:x1] = skel_inside
    return out


def _saliency_otsu_threshold(s_vals, min_floor):
    """Compute an Otsu-calibrated saliency support threshold without clipping large objects."""
    if s_vals.size == 0 or float(s_vals.max()) <= 0.0:
        return float(min_floor)
    vals_u8 = np.clip(s_vals, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(vals_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return max(float(min_floor), min(float(otsu_val), float(s_vals.max()) * 0.55))


def profile_component_shape(region):
    """Classify a binary region contour into circular, rectangular, triangular, or concave topology."""
    mask_u8 = (region > 0).astype(np.uint8)
    fg_area = int(mask_u8.sum())
    if fg_area < 8:
        return {
            "shape_class": "circular",
            "circularity": 0.0,
            "rectangularity": 0.0,
            "solidity": 1.0,
            "vertices": 0,
            "tri_fill": 0.0,
            "aspect_ratio": 1.0,
            "has_hole": False,
            "contour": None,
            "approx": None,
            "rect_box": None,
            "tri_pts": None,
            "filled_outer": mask_u8,
            "hull_mask": mask_u8,
        }

    # Strip 1-px noise whiskers on solid components before contour profiling while leaving cracks/thin rings intact.
    prof_u8 = mask_u8
    if fg_area >= 400:
        opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if int(opened.sum()) >= fg_area * 0.85:
            prof_u8 = opened

    cnts, hier = cv2.findContours(prof_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        cnts, hier = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {
            "shape_class": "circular",
            "circularity": 0.0,
            "rectangularity": 0.0,
            "solidity": 1.0,
            "vertices": 0,
            "tri_fill": 0.0,
            "aspect_ratio": 1.0,
            "has_hole": False,
            "contour": None,
            "approx": None,
            "rect_box": None,
            "tri_pts": None,
            "filled_outer": mask_u8,
            "hull_mask": mask_u8,
        }

    outer_idx = max(range(len(cnts)), key=lambda i: cv2.contourArea(cnts[i]))
    cnt = cnts[outer_idx]
    contour_area = max(1.0, float(cv2.contourArea(cnt)))
    perimeter = max(1.0, float(cv2.arcLength(cnt, True)))
    circularity = float(min(1.0, 4.0 * np.pi * contour_area / (perimeter * perimeter)))

    filled_outer = np.zeros_like(prof_u8)
    cv2.drawContours(filled_outer, [cnt], -1, 1, -1)
    hole_pixels = int(((filled_outer > 0) & (mask_u8 == 0)).sum())
    has_hole = hole_pixels >= max(12, int(fg_area * 0.03))
    if hier is not None and hier[0][outer_idx][2] != -1 and not has_hole:
        child = hier[0][outer_idx][2]
        while child != -1:
            if cv2.contourArea(cnts[child]) >= max(12.0, fg_area * 0.03):
                has_hole = True
                break
            child = int(hier[0][child][0])

    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    hull_mask = np.zeros_like(mask_u8)
    cv2.fillPoly(hull_mask, [hull], 1)
    # Use actual denoised component area against its convex hull so holes and genuine bays read as non-convex.
    prof_area = max(1, int(prof_u8.sum()))
    solidity = float(min(1.0, prof_area / hull_area))

    min_rect = cv2.minAreaRect(cnt)
    rw, rh = min_rect[1]
    rw, rh = max(1.0, float(rw)), max(1.0, float(rh))
    rect_box = cv2.boxPoints(min_rect).astype(np.float32)
    rectangularity = float(min(1.0, contour_area / max(1.0, rw * rh)))
    aspect_ratio = float(max(rw, rh) / max(1.0, min(rw, rh)))

    approx4 = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
    approx55 = cv2.approxPolyDP(cnt, 0.055 * perimeter, True)
    vertices = int(len(approx4))

    tri_area, tri_pts_raw = cv2.minEnclosingTriangle(cnt.astype(np.float32))
    tri_fill = float(min(1.0, contour_area / max(1.0, float(tri_area)))) if tri_area and tri_area > 0 else 0.0
    tri_pts = None if tri_pts_raw is None else tri_pts_raw.reshape(-1, 2).astype(np.float32)

    if has_hole or solidity < 0.82 or (aspect_ratio >= 3.6 and circularity < 0.45):
        shape_class = "concave"
    elif rectangularity >= 0.78 and (
        vertices == 4 or (rectangularity >= 0.84 and circularity < 0.86 and tri_fill < 0.78)
    ):
        shape_class = "rectangular"
    elif (vertices == 3 or len(approx55) == 3 or tri_fill >= 0.78) and circularity < 0.76:
        shape_class = "triangular"
    else:
        shape_class = "circular"

    return {
        "shape_class": shape_class,
        "circularity": round(circularity, 4),
        "rectangularity": round(rectangularity, 4),
        "solidity": round(solidity, 4),
        "vertices": vertices,
        "tri_fill": round(tri_fill, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "has_hole": bool(has_hole),
        "contour": cnt,
        "approx": approx4,
        "approx55": approx55,
        "rect_box": rect_box,
        "tri_pts": tri_pts,
        "filled_outer": filled_outer,
        "hull_mask": hull_mask,
    }


def _find_negative_concavity_seeds(mask_u8, shape_info, max_neg=3, saliency_map=None, roi_mask=None):
    """Extract negative background seeds inside genuine holes and background-like hull concavities."""
    neg = []
    filled_outer = shape_info["filled_outer"]
    hull_mask = shape_info["hull_mask"]
    fg_area = max(1, int((mask_u8 > 0).sum()))
    h, w = mask_u8.shape[:2]

    bg_sal_cap = None
    if saliency_map is not None:
        ref_vals = saliency_map[roi_mask] if roi_mask is not None and roi_mask.any() else saliency_map.ravel()
        if ref_vals.size > 0:
            bg_sal_cap = max(14.0, float(np.percentile(ref_vals, 35)))

    # 1. Enclosed holes inside component (e.g., hexagonal nuts, washers, rings)
    holes = ((filled_outer > 0) & (mask_u8 == 0)).astype(np.uint8)
    if holes.any():
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(holes)
        for idx in np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1:
            if int(stats[idx, cv2.CC_STAT_AREA]) < max(12, int(fg_area * 0.02)):
                continue
            comp = (cc == idx).astype(np.uint8)
            dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
            _, dmax, _, pt = cv2.minMaxLoc(dist)
            if dmax >= 1.5:
                if bg_sal_cap is not None and float(saliency_map[int(pt[1]), int(pt[0])]) > bg_sal_cap:
                    continue
                neg.append([float(pt[0]), float(pt[1])])
            if len(neg) >= max_neg:
                return neg

    # 2. Deep exterior concavities (e.g., L-shape elbow bay, U-shape channel mouth)
    concavities = ((hull_mask > 0) & (filled_outer == 0) & (mask_u8 == 0)).astype(np.uint8)
    min_bay_area = max(64, int(fg_area * 0.08))
    min_bay_depth = max(3.0, min(h, w) * 0.025) if saliency_map is None else max(6.0, min(h, w) * 0.04)
    if concavities.any() and len(neg) < max_neg:
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(concavities)
        for idx in np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1:
            if int(stats[idx, cv2.CC_STAT_AREA]) < min_bay_area:
                continue
            comp = (cc == idx).astype(np.uint8)
            dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
            _, dmax, _, pt = cv2.minMaxLoc(dist)
            if dmax >= min_bay_depth:
                if bg_sal_cap is not None and float(saliency_map[int(pt[1]), int(pt[0])]) > bg_sal_cap:
                    continue
                neg.append([float(pt[0]), float(pt[1])])
            if len(neg) >= max_neg:
                break
    return neg


def extract_shape_adaptive_seeds(region, max_pos=5, max_neg=3, saliency_map=None, roi_mask=None):
    """Generate topology-aware positive and negative seed points for a binary region component.

    Supports circular/elliptical (DIST_L2), rectangular (center + 20% corner-inset 5-point),
    triangular (25% apex-inward), and concave/hollow/elongated (Medial Axis skeleton + hole/bay negatives).
    """
    mask_u8 = (region > 0).astype(np.uint8)
    info = profile_component_shape(mask_u8)
    shape_class = info["shape_class"]
    h, w = mask_u8.shape[:2]

    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    _, dmax, _, max_pt = cv2.minMaxLoc(dist)
    cx_int, cy_int = float(max_pt[0]), float(max_pt[1])
    pos = []
    neg = []

    def _add_pos(px, py, min_sep=3.0):
        sx, sy = _snap_point_to_mask(mask_u8, px, py)
        if all((sx - ox) ** 2 + (sy - oy) ** 2 >= min_sep ** 2 for ox, oy in pos):
            pos.append([sx, sy])

    if shape_class == "rectangular":
        _add_pos(cx_int, cy_int)
        corners = None
        approx = info.get("approx")
        if approx is not None and len(approx) == 4:
            corners = approx.reshape(-1, 2).astype(np.float32)
        elif info.get("rect_box") is not None:
            corners = info["rect_box"]
        if corners is not None and len(corners) == 4:
            center_xy = corners.mean(axis=0)
            cx_ref, cy_ref = _snap_point_to_mask(mask_u8, float(center_xy[0]), float(center_xy[1]))
            for vx, vy in corners:
                # 20% inward offset from corner toward interior center preserves sharp 90-deg corners
                ix = float(vx + 0.20 * (cx_ref - vx))
                iy = float(vy + 0.20 * (cy_ref - vy))
                _add_pos(ix, iy)
    elif shape_class == "triangular":
        verts = None
        approx = info.get("approx")
        approx55 = info.get("approx55")
        if approx is not None and len(approx) == 3:
            verts = approx.reshape(-1, 2).astype(np.float32)
        elif approx55 is not None and len(approx55) == 3:
            verts = approx55.reshape(-1, 2).astype(np.float32)
        elif info.get("tri_pts") is not None and len(info["tri_pts"]) == 3:
            verts = info["tri_pts"]
        if verts is not None and len(verts) == 3:
            cent = verts.mean(axis=0)
            cx_ref, cy_ref = _snap_point_to_mask(mask_u8, float(cent[0]), float(cent[1]))
            for vx, vy in verts:
                # 25% pull vector from sharp apex toward centroid prevents tip truncation
                ix = float(vx + 0.25 * (cx_ref - vx))
                iy = float(vy + 0.25 * (cy_ref - vy))
                _add_pos(ix, iy)
            _add_pos(cx_ref, cy_ref)
        else:
            _add_pos(cx_int, cy_int)
    elif shape_class == "concave":
        skel = _skeletonize_binary(mask_u8)
        # Filter outer 1-px skeleton spurs on solid concave/curved objects while keeping full skeleton on hairline defects.
        ridge_floor = max(2.0, float(dmax) * 0.28) if dmax >= 3.0 else 0.0
        sy, sx = np.where(skel & (mask_u8 > 0) & (dist >= ridge_floor))
        if len(sx) == 0:
            sy, sx = np.where(skel & (mask_u8 > 0))
        if len(sx) > 0:
            pts_arr = np.column_stack([sx, sy]).astype(np.float32)
            # Start greedy farthest-point sampling from skeleton ridge pixel with largest interior clearance
            skel_dists = dist[sy, sx]
            start_i = int(np.argmax(skel_dists))
            chosen = [pts_arr[start_i]]
            min_d2 = np.sum((pts_arr - chosen[0]) ** 2, axis=1)
            k_target = min(max(3, max_pos), len(pts_arr))
            while len(chosen) < k_target:
                next_i = int(np.argmax(min_d2))
                if min_d2[next_i] < 9.0:
                    break
                chosen.append(pts_arr[next_i])
                d2_new = np.sum((pts_arr - chosen[-1]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2_new)
            for px, py in chosen:
                _add_pos(float(px), float(py), min_sep=2.5)
        else:
            _add_pos(cx_int, cy_int)
        neg = _find_negative_concavity_seeds(
            mask_u8, info, max_neg=max_neg, saliency_map=saliency_map, roi_mask=roi_mask
        )
    else:
        avail = dist.copy()
        radius_excl = max(6, int(min(h, w) * 0.12))
        for _ in range(min(3, max_pos)):
            _, depth, _, pt = cv2.minMaxLoc(avail)
            if depth < max(0.5, float(dmax) * 0.35):
                break
            _add_pos(float(pt[0]), float(pt[1]), min_sep=2.5)
            cv2.circle(avail, pt, radius_excl, 0, -1)

    if not pos:
        _add_pos(cx_int, cy_int, min_sep=0.0)

    metrics = {
        "shape_class": shape_class,
        "circularity": info["circularity"],
        "rectangularity": info["rectangularity"],
        "solidity": info["solidity"],
        "vertices": info["vertices"],
        "tri_fill": info["tri_fill"],
        "aspect_ratio": info["aspect_ratio"],
        "has_hole": info["has_hole"],
    }
    return pos[:max_pos], neg[:max_neg], metrics


def compute_saliency_map(image, box=None, denoise=True, color_distance="opencv8"):
    """Color-distance saliency plus local luminance residual.

    ``opencv8`` preserves the historical Euclidean distance in OpenCV's uint8
    Lab encoding. ``cie76`` computes the color-distance term in floating-point
    CIELAB (L* in [0, 100], a*/b* in their native units). Background-color
    clusters and the luminance residual are shared between modes so an ablation
    changes only the color-distance coordinates.
    """
    if color_distance not in {"opencv8", "cie76"}:
        raise ValueError("color_distance must be 'opencv8' or 'cie76'")
    height, width = image.shape[:2]
    bx1, by1, bx2, by2 = (0, 0, width, height) if box is None else [int(v) for v in box]
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(width, bx2), min(height, by2)
    roi_mask = np.zeros((height, width), bool)
    roi_mask[by1:by2, bx1:bx2] = True
    ring = _clipped_ring_mask(height, width, (bx1, by1, bx2, by2))

    proc = cv2.GaussianBlur(image, (3, 3), 0) if denoise else image
    lab_u8 = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_for_distance = lab_u8
    if color_distance == "cie76":
        proc_float = proc.astype(np.float32) / 255.0
        lab_for_distance = cv2.cvtColor(proc_float, cv2.COLOR_BGR2LAB)
    border = lab_u8[ring]
    if len(border) == 0:
        return np.zeros((height, width), np.float32), roi_mask, ring
    sample_step = max(1, len(border) // 600)
    sample_u8 = border[::sample_step]
    sample_distance = lab_for_distance[ring][::sample_step]
    quantized = (sample_u8 // 16).astype(np.int16)
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    centers = []
    covered = 0
    for idx in order[:4]:
        if centers and counts[idx] < len(sample_u8) * 0.10:
            break
        members = sample_distance[np.all(quantized == colors[idx], axis=1)]
        centers.append(np.median(members, axis=0))
        covered += int(counts[idx])
        if covered >= len(sample_u8) * 0.80:
            break
    dE = np.minimum.reduce([np.linalg.norm(lab_for_distance - c, axis=2) for c in centers])

    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    k_med = max(17, min(55, (min(bw, bh) // 3) | 1))
    # Keep this residual identical across color-distance modes for a controlled
    # comparison; only the Delta-E coordinates change in the ablation.
    l_u8 = np.clip(lab_u8[:, :, 0], 0, 255).astype(np.uint8)
    l_bg = cv2.medianBlur(l_u8, k_med).astype(np.float32)
    res = np.abs(lab_u8[:, :, 0] - l_bg)
    ring_res = res[ring]
    med_res = float(np.median(ring_res))
    mad = max(2.0, float(np.median(np.abs(ring_res - med_res)) * 1.4826))
    z_res = np.maximum(0.0, (res - med_res) / mad * 6.0)
    score = np.maximum(dE, z_res).astype(np.float32) * roi_mask
    return score, roi_mask, ring


def extract_contrastive_anchors(score, roi_mask, ring, rejected_mask=None, tau=14.0, max_pos=5, max_neg=4):
    """Extract shape-adaptive foreground interior anchors (label=1) and negative hole/background anchors (label=0)."""
    s_roi = score[roi_mask]
    if s_roi.size == 0 or float(s_roi.max()) <= 0.0:
        return [], [], np.zeros_like(roi_mask)
    thr = _saliency_otsu_threshold(s_roi, tau)
    sup = (score >= thr) & roi_mask

    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(sup.astype(np.uint8) * 255)
    pos = []
    shape_neg = []
    if n_cc > 1:
        best_i, best_sc = 1, -1.0
        for idx in range(1, n_cc):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 8:
                continue
            comp = cc == idx
            ring_ov = float(comp[ring].mean()) if ring.any() else 0.0
            sc = float(score[comp].mean()) * (area ** 0.35) * (1.0 - 0.5 * ring_ov)
            if sc > best_sc:
                best_sc, best_i = sc, idx
        if best_sc > 0:
            best_comp = (cc == best_i).astype(np.uint8)
            pos, shape_neg, _ = extract_shape_adaptive_seeds(
                best_comp, max_pos=max_pos, max_neg=max_neg, saliency_map=score, roi_mask=roi_mask
            )
    if not pos:
        cy_m, cx_m = np.unravel_index(np.argmax(score), score.shape)
        pos.append([float(cx_m), float(cy_m)])

    neg = list(shape_neg)
    if rejected_mask is not None and rejected_mask.any():
        fp = rejected_mask & roi_mask & (score <= np.percentile(s_roi, 40))
        if fp.any():
            fy, fx = np.where(fp)
            for k in np.linspace(0, len(fx) - 1, min(3, len(fx)), dtype=int):
                neg.append([float(fx[k]), float(fy[k])])
    if ring.any() and len(neg) < max_neg + 4:
        ry, rx = np.where(ring & (score <= np.percentile(score[ring], 30)))
        if len(rx) > 0:
            for k in np.linspace(0, len(rx) - 1, min(max_neg, len(rx)), dtype=int):
                neg.append([float(rx[k]), float(ry[k])])
    return pos, neg[: max_neg + 4], sup


def _discover_regions(image, box=None, min_contrast=22.0, allow_dark=False, max_border_mean=0.20,
                      domain_mode="agnostic", min_area_frac=0.004, color_distance="opencv8"):
    """Find domain-adaptive interior seed regions using shape-aware morphology & topology seeding."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (0, 0, width, height) if box is None else box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return []
    # Prompt discovery is bounded; returned coordinates remain original pixels.
    roi = image[y1:y2, x1:x2]
    factor = min(1.0, 512 / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else roi
    h, w = small.shape[:2]

    if domain_mode != "legacy":
        saliency, roi_m, ring = compute_saliency_map(small, color_distance=color_distance)
        s_vals = saliency[roi_m]
        thr = _saliency_otsu_threshold(s_vals, min_contrast * (0.7 if allow_dark else 0.85))
        support = ((saliency >= thr) & roi_m).astype(np.uint8) * 255
        support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        min_comp_px = max(10, int(h * w * min_area_frac))
    else:
        saliency, roi_m = None, None
        lab_u8 = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        if allow_dark:
            l_ch, a_ch, b_ch = cv2.split(lab_u8)
            l_ch = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
            lab = cv2.merge([l_ch, a_ch, b_ch]).astype(np.float32)
        else:
            lab = lab_u8.astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        ring = np.zeros((h, w), bool)
        band = max(1, min(h, w) // 40)
        ring[:band] = ring[-band:] = True
        ring[:, :band] = ring[:, -band:] = True
        border = lab[ring][::max(1, int(ring.sum()) // 600)]
        quantized = (border // 16).astype(np.int16)
        colors, counts = np.unique(quantized, axis=0, return_counts=True)
        order = np.argsort(counts)[::-1]
        centers = []
        covered = 0
        for index in order[:8]:
            if centers and counts[index] < len(border) * 0.08:
                break
            members = border[np.all(quantized == colors[index], axis=1)]
            centers.append(np.median(members, axis=0))
            covered += counts[index]
            if covered >= len(border) * 0.80:
                break
        contrast = np.minimum.reduce([np.linalg.norm(lab - color, axis=2) for color in centers])
        if allow_dark:
            skin = (hsv[:, :, 0] <= 115) & (hsv[:, :, 2] >= 12) & ((hsv[:, :, 1] >= 25) | (contrast >= min_contrast + 8.0))
        else:
            skin = (hsv[:, :, 0] <= 100) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 30)
        support = np.zeros((h, w), np.uint8)
        support[skin & (contrast >= min_contrast)] = 255
        support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        min_comp_px = max(24, int(h * w * min_area_frac))

    count, components, stats, _ = cv2.connectedComponentsWithStats(support)
    regions = []
    for index in np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1:
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_comp_px:
            continue
        raw_region = (components == index).astype(np.uint8)
        if float(raw_region[ring].mean()) > max_border_mean or area > h * w * 0.80:
            continue

        prelim = profile_component_shape(raw_region)
        s_cls = prelim["shape_class"]
        if s_cls == "circular":
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            region = cv2.morphologyEx(raw_region, cv2.MORPH_CLOSE, kernel)
        elif s_cls in ("rectangular", "triangular"):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            region = cv2.morphologyEx(raw_region, cv2.MORPH_CLOSE, kernel)
        else:
            # Preserve concave notches and central holes on concave/hollow/elongated topologies.
            region = raw_region

        pos_pts, neg_pts, shape_metrics = extract_shape_adaptive_seeds(
            region, max_pos=5, max_neg=3, saliency_map=saliency, roi_mask=roi_m
        )
        points = [[float(x1 + px / factor), float(y1 + py / factor)] for px, py in pos_pts]
        neg_points = [[float(x1 + nx / factor), float(y1 + ny / factor)] for nx, ny in neg_pts]
        ys_reg, xs_reg = np.where(region > 0)
        if points and len(xs_reg) > 0:
            bx, by = int(xs_reg.min()), int(ys_reg.min())
            bx2_r, by2_r = int(xs_reg.max()) + 1, int(ys_reg.max()) + 1
            regions.append({
                "points": points,
                "negative_points": neg_points,
                "shape_class": shape_metrics["shape_class"],
                "shape_metrics": shape_metrics,
                "box": [x1 + bx / factor, y1 + by / factor, x1 + bx2_r / factor, y1 + by2_r / factor],
            })
        if len(regions) == 8:
            break
    return regions


def foreground_regions(image, box=None, domain_mode="agnostic", min_area_frac=0.004, color_distance="opencv8"):
    return _discover_regions(
        image, box=box, min_contrast=22.0, allow_dark=False,
        max_border_mean=0.20, domain_mode=domain_mode, min_area_frac=min_area_frac,
        color_distance=color_distance,
    )


def relaxed_foreground_regions(image, box=None, domain_mode="agnostic", min_area_frac=0.004, color_distance="opencv8"):
    """Layer-2 fallback seed finder for dark, specular, or low-contrast objects."""
    return _discover_regions(
        image, box=box, min_contrast=15.0, allow_dark=True,
        max_border_mean=0.30, domain_mode=domain_mode, min_area_frac=min_area_frac,
        color_distance=color_distance,
    )


def audit_roi_mask_candidate(mask, saliency_score, roi_mask, ring):
    """Audit a localized ROI mask candidate without requiring ground truth.

    Returns (suspected_bad, geometric_bad, reasons, metrics).
    """
    m_roi = (mask > 0) & roi_mask
    area = int(m_roi.sum())
    roi_area = int(roi_mask.sum())
    if area < 8 or roi_area == 0:
        return True, True, ["Mask ว่างหรือเล็กเกินไปใน ROI"], {"fill": 0.0, "ring_fill": 0.0, "saliency_ratio": 0.0}

    fill = area / max(1, roi_area)
    outside = int(((mask > 0) & (~roi_mask)).sum())
    ring_fill = float((mask > 0)[ring].mean()) if ring.any() else 0.0
    reasons = []
    geometric_bad = False

    if outside > int((mask > 0).sum()) * 0.25:
        reasons.append("Mask ล้นออกนอกกรอบ ROI")
        geometric_bad = True
    if fill > 0.80 and ring_fill > 0.50:
        reasons.append("Mask ท่วมกรอบ ROI ชิดขอบพื้นหลัง")
        geometric_bad = True

    inv = ((~m_roi) & roi_mask).astype(np.uint8) * 255
    roi_interior = cv2.erode(roi_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    roi_edge = roi_mask & (~roi_interior)
    n_cc, hole_cc, stats, _ = cv2.connectedComponentsWithStats(inv)
    hole = sum(
        int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)
        if not (roi_edge & (hole_cc == i)).any()
        and stats[i, 4] > max(100, area * 0.18)
    )
    if hole > max(100, area * 0.18) and ring_fill > 0.22:
        reasons.append("พบช่องว่างปิดล้อมกลาง Mask ใน ROI")
        geometric_bad = True

    in_s = float(saliency_score[m_roi].mean())
    out_m = roi_mask & (~m_roi)
    out_s = float(saliency_score[out_m].mean()) if out_m.any() else 0.0
    ratio = (in_s + 1.0) / (out_s + 1.0)
    if ratio < 1.25 and fill > 0.12:
        reasons.append(f"ความต่างเชิงความเด่นเทียบฉากหลังใน ROI ต่ำ ({ratio:.2f})")

    metrics = {
        "fill": round(fill, 4),
        "ring_fill": round(ring_fill, 4),
        "outside_px": outside,
        "hole_px": hole,
        "saliency_ratio": round(ratio, 4),
    }
    return bool(reasons), geometric_bad, reasons, metrics


def audit_mask_background(image, mask, detector_boxes=None, profile="standard"):
    """Check whether a mask likely labeled background instead of a target object/defect."""
    inside = mask > 0
    height, width = inside.shape
    area = int(inside.sum())
    if area == 0:
        return True, ["Mask ว่างเปล่า"], {"area_frac": 0.0, "perimeter_frac": 0.0, "corners": 0}

    area_frac = area / inside.size
    perimeter = np.concatenate([inside[0], inside[-1], inside[1:-1, 0], inside[1:-1, -1]])
    perim_frac = float(perimeter.mean())
    corners = int(inside[0, 0]) + int(inside[0, -1]) + int(inside[-1, 0]) + int(inside[-1, -1])
    min_area_frac = 0.00015 if profile == "micro_defect" else 0.005

    reasons = []
    if corners >= 3 and perim_frac > 0.30:
        reasons.append("Mask คลุมมุมภาพและชิดขอบรอบด้าน")
    if area_frac > 0.80 or (area_frac > 0.55 and perim_frac > 0.35):
        reasons.append("Mask มีขนาดใหญ่ผิดปกติและล้นชิดขอบภาพ")
    if area < 8 or area_frac < min_area_frac:
        reasons.append(f"Mask เล็กเกินไป (<{min_area_frac * 100:.3f}% ของภาพ)")

    # Inverted masks leave the actual object as a large enclosed hole inside the mask.
    inv_u8 = (~inside).astype(np.uint8) * 255
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(inv_u8)
    hole_area = 0
    hole_floor = 100 if profile == "micro_defect" else 400
    if n_cc > 1:
        for idx in range(1, n_cc):
            bx, by, bw, bh, c_area = (int(v) for v in stats[idx])
            if bx > 0 and by > 0 and bx + bw < width and by + bh < height and c_area > max(hole_floor, area * 0.18):
                hole_area += c_area
    if hole_area > max(hole_floor, area * 0.18) and perim_frac > 0.22:
        reasons.append("พบช่องว่างขนาดใหญ่กลาง Mask (อาจสลับไปเลือกพื้นหลัง)")

    inside_ratio = None
    if detector_boxes:
        box_mask = np.zeros((height, width), bool)
        for box in detector_boxes:
            x1, y1, x2, y2 = box[:4]
            box_mask[max(0, int(y1)):min(height, int(np.ceil(y2))), max(0, int(x1)):min(width, int(np.ceil(x2)))] = True
        if box_mask.any():
            inside_ratio = float((inside & box_mask).sum() / area)
            if inside_ratio < 0.45:
                reasons.append(f"Mask อยู่นอกกรอบวัตถุที่โมเดลตรวจพบ ({inside_ratio * 100:.0f}% อยู่ในกรอบ)")

    if not detector_boxes and perim_frac > 0.25 and area_frac > 0.40 and image is not None:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring = np.zeros((height, width), bool)
        band = max(1, min(height, width) // 40)
        ring[:band] = ring[-band:] = True
        ring[:, :band] = ring[:, -band:] = True
        border_med = np.median(lab[ring], axis=0)
        non_mask = ~inside
        if non_mask.any():
            mask_dist = float(np.median(np.linalg.norm(lab[inside][::max(1, area // 800)] - border_med, axis=1)))
            outside_n = int(non_mask.sum())
            non_mask_dist = float(np.median(np.linalg.norm(lab[non_mask][::max(1, outside_n // 800)] - border_med, axis=1)))
            if non_mask_dist >= 18.0 and mask_dist < non_mask_dist * 0.55:
                reasons.append("สีใน Mask กลืนกับสีขอบภาพมากกว่าวัตถุตรงกลาง")

    metrics = {
        "area_frac": round(area_frac, 4),
        "perimeter_frac": round(perim_frac, 4),
        "corners": corners,
        "hole_area": hole_area,
        "inside_yolo_ratio": None if inside_ratio is None else round(inside_ratio, 4),
    }
    return bool(reasons), reasons, metrics


def validate_prediction(mask, box=None, points=None, labels=None):
    """Reject masks that ignore explicit prompts or mostly select the frame."""
    inside = mask > 0
    height, width = inside.shape
    area = int(inside.sum())
    if not area:
        raise ValueError("AI สร้าง Mask ว่าง กรุณาคลิกจุดบนวัตถุเป้าหมาย")
    if points is not None:
        for (x, y), label in zip(points, labels):
            if bool(inside[int(y), int(x)]) != bool(label):
                raise ValueError("Mask ไม่ตรงกับจุดวัตถุ/พื้นหลัง กรุณาปรับกรอบหรือจุดแล้วลองใหม่")
    perimeter = np.concatenate([inside[0], inside[-1], inside[1:-1, 0], inside[1:-1, -1]])
    if area / inside.size > 0.90 or (area / inside.size > 0.55 and perimeter.mean() > 0.35):
        raise ValueError("Mask อาจเลือกพื้นหลัง กรุณาลากกรอบให้ชิดวัตถุและเพิ่มจุดบนวัตถุเป้าหมาย")
    if box is not None:
        x1, y1, x2, y2 = box
        enclosed = inside[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].sum()
        if enclosed < area * 0.90:
            raise ValueError("Mask ล้นกรอบวัตถุ กรุณาปรับกรอบให้ครอบวัตถุเป้าหมายทั้งชิ้น")
    return mask
