"""Raster metrics: pixel, boundary band, object matching, outline accuracy.

Every function returns *counters* (integers, sums), never ratios: ratios are derived only
after the counters are summed over regions (:mod:`roofbench.scoring`), so a dataset score
is the score of all its regions taken as one, not an average of per-region scores.
"""
import warnings

import numpy as np
from scipy import ndimage as ndi

#: An outline is traced when it stays within this many ground metres of the other side's.
OUTLINE_TOL_M = 1.0
#: Width of the band around the ground-truth edge that ``boundary`` scores, metres.
BOUNDARY_WIDTH_M = 1.0
#: Predicted and ground-truth instances match when their IoU exceeds this.
OBJECT_MATCH_IOU = 0.5
#: Predicted instances smaller than this many pixels are dropped before matching.
MIN_INSTANCE_PX = 100
#: For ``outline_ext``: a ground-truth roof is found when the prediction covers more than
#: this share of it.
OUTLINE_EXT_FOUND = 0.5


def confusion(pred, gt):
    """``(tp, fp, fn)`` of two boolean masks."""
    tp = int(np.count_nonzero(pred & gt))
    return tp, int(np.count_nonzero(pred)) - tp, int(np.count_nonzero(gt)) - tp


def pixel_counts(pred, gt):
    tp, fp, fn = confusion(pred, gt)
    return {'pxl_tp': tp, 'pxl_fp': fp, 'pxl_fn': fn}


def boundary_counts(pred, gt, gsd, width_m=BOUNDARY_WIDTH_M):
    """Pixel counters inside a band *width_m* wide straddling the ground-truth edge.

    The band is Euclidean (a distance transform, not iterated dilation) and seeded from the
    merged mask, so a wall two touching roofs share is interior. Below two pixels the band
    would be empty, so it is widened to one pixel each side, with a warning.
    """
    if gt.all() or not gt.any():
        return {'bnd_tp': 0, 'bnd_fp': 0, 'bnd_fn': 0}
    radius = 0.5 * width_m / gsd
    if radius < 1.0:
        warnings.warn(f'boundary: a {width_m:g} m band is {2 * radius:.2f} px at {gsd:.3f} m/px; '
                      'widening it to 2 px')
        radius = 1.0
    band = (((ndi.distance_transform_edt(gt) <= radius) & gt)
            | ((ndi.distance_transform_edt(~gt) <= radius) & ~gt))
    tp, fp, fn = confusion(pred & band, gt & band)
    return {'bnd_tp': tp, 'bnd_fp': fp, 'bnd_fn': fn}


def relabel(labels, min_size=0):
    """Instance ids renumbered ``1..n``, instances under *min_size* pixels dropped."""
    ids, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    keep = (ids != 0) & (counts >= min_size)
    new = np.zeros(len(ids), dtype=np.int64)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[inverse].reshape(labels.shape), int(keep.sum())


def match_instances(gt_labels, pred_labels, iou_thr=OBJECT_MATCH_IOU):
    """``(n, 2)`` matched ``(gt_id, pred_id)`` pairs at IoU > *iou_thr*.

    Both maps labelled ``1..n``. Above IoU 0.5 an instance can overlap only one instance on
    the other side by that much, so the pairs are one-to-one without an assignment step.
    """
    n_gt, n_pred = int(gt_labels.max()), int(pred_labels.max())
    if not n_gt or not n_pred:
        return np.zeros((0, 2), dtype=int)
    overlap = (gt_labels > 0) & (pred_labels > 0)
    stride = n_pred + 1
    keys, inter = np.unique(gt_labels[overlap].astype(np.int64) * stride + pred_labels[overlap],
                            return_counts=True)
    g, p = (keys // stride).astype(int), (keys % stride).astype(int)
    area_g = np.bincount(gt_labels.ravel(), minlength=n_gt + 1)
    area_p = np.bincount(pred_labels.ravel(), minlength=n_pred + 1)
    matched = inter / (area_g[g] + area_p[p] - inter) > iou_thr
    return np.stack([g[matched], p[matched]], axis=1)


def object_counts(gt_labels, pred_labels, pairs):
    tp = len(pairs)
    return {'obj_tp': tp, 'obj_fp': int(pred_labels.max()) - tp,
            'obj_fn': int(gt_labels.max()) - tp}


def _edge(mask):
    return mask & ~ndi.binary_erosion(mask)


def outlines_within(a, b, tol_px):
    """Whether the edges of masks *a* and *b* are within *tol_px* of each other, both ways."""
    ea, eb = _edge(a), _edge(b)
    return bool(ndi.distance_transform_edt(~eb)[ea].max() <= tol_px
                and ndi.distance_transform_edt(~ea)[eb].max() <= tol_px)


def outline_counts(gt_labels, pred_labels, pairs, ground_gsd, tol_m=OUTLINE_TOL_M):
    """How many matched instances are traced within *tol_m* all the way round.

    Two-way Hausdorff distance between the rasterized outlines of each matched pair, on the
    pair's joint bounding box. ``outline_n`` equals ``obj_tp``.
    """
    if not len(pairs):
        return {'outline_ok': 0, 'outline_n': 0}
    tol_px = tol_m / ground_gsd
    gt_boxes, pred_boxes = ndi.find_objects(gt_labels), ndi.find_objects(pred_labels)
    ok = 0
    for g, p in pairs:
        box = tuple(slice(min(a.start, b.start), max(a.stop, b.stop))
                    for a, b in zip(gt_boxes[g - 1], pred_boxes[p - 1]))
        ok += outlines_within(gt_labels[box] == g, pred_labels[box] == p, tol_px)
    return {'outline_ok': ok, 'outline_n': len(pairs)}


def outline_ext_counts(pred, gt, gt_labels, ground_gsd, tol_m=OUTLINE_TOL_M):
    """``outline`` with instance separation taken out.

    Edges are those of the *merged* masks on both sides, so a wall two roofs share is
    interior; the ground-truth instances only supply the units. Every pixel belongs to its
    nearest ground-truth roof. A roof is *found* when the prediction covers more than
    :data:`OUTLINE_EXT_FOUND` of it, and traced when every ground-truth edge pixel of it lies
    within *tol_m* of a predicted edge, and every predicted edge pixel in its cell (of a
    predicted component overlapping it) lies within *tol_m* of a ground-truth edge or of a
    wall between two ground-truth roofs.
    """
    n = int(gt_labels.max())
    if not n or not pred.any():
        return {'outline_ext_ok': 0, 'outline_ext_n': 0}
    area = np.bincount(gt_labels.ravel(), minlength=n + 1)
    covered = np.bincount(gt_labels[pred], minlength=n + 1)
    found = covered[1:] > OUTLINE_EXT_FOUND * area[1:]
    if not found.any():
        return {'outline_ext_ok': 0, 'outline_ext_n': 0}

    tol_px = tol_m / ground_gsd
    edge_gt, edge_pred = _edge(gt), _edge(pred)
    wall_gt = gt & (gt_labels == 0)
    idx = ndi.distance_transform_edt(gt_labels == 0, return_distances=False, return_indices=True)
    cell = gt_labels[idx[0], idx[1]]
    del idx
    index = np.arange(1, n + 1)

    worst_gt = ndi.maximum(ndi.distance_transform_edt(~edge_pred),
                           labels=np.where(edge_gt, cell, 0), index=index)

    comp, _ = ndi.label(pred)
    ov = pred & (gt_labels > 0)
    overlapping = np.unique(comp[ov].astype(np.int64) * (n + 1) + gt_labels[ov])
    own = np.zeros_like(edge_pred)
    own[edge_pred] = np.isin(comp[edge_pred].astype(np.int64) * (n + 1) + cell[edge_pred],
                             overlapping)
    worst_pred = ndi.maximum(ndi.distance_transform_edt(~(edge_gt | wall_gt)),
                             labels=np.where(own, cell, 0), index=index)

    ok = found & (np.asarray(worst_gt) <= tol_px) & (np.asarray(worst_pred) <= tol_px)
    return {'outline_ext_ok': int(ok.sum()), 'outline_ext_n': int(found.sum())}
