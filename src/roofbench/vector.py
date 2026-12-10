"""Vector metrics on the polygons a model delivers: object matching and polygon regularity.

``vector``
    Predicted polygons paired one-to-one with the ground-truth polygons at IoU > 0.5
    (precision / recall / F1), plus the IoU of the two polygon *sets* by area.

``regularization`` — the Polygon Regularity Score (PRS)
    How well the corners of the delivered polygons reproduce the markup's corners, over
    the paired buildings. A *corner* is a vertex where the outline turns by at least
    :data:`MIN_TURN_DEG`, on both sides. Corners are paired one-to-one within
    :data:`CORNER_DIST_M`, only within a building pair; a paired corner at distance ``d``
    earns ``1 - d / CORNER_DIST_M`` and an unpaired one on either side earns nothing::

        PRS = 2 * sum(credit) / (n_gt_corners + n_pred_corners)

    A soft corner F1: with full credit per pair it is the corner F1 at 1 m, and with the
    linear credit it equals that F1 averaged over every tolerance from 0 to 1 m (for the
    same pairing). Missing corners and extra ones (a pixel staircase, wobble, doubled
    vertices) cost the same.

Both run in the region's UTM zone, from counters only.
"""
import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry.polygon import orient

POLYGON_MATCH_IOU = 0.5
CORNER_DIST_M = 1.0
MIN_TURN_DEG = 10.0
# Building pairs are moved this far apart before one corner matching, so no corner can
# reach another building's.
_PAIR_SPACING_M = 1e5


def valid_polygons(geoms):
    """*geoms* as an object array with every invalid geometry repaired to its polygonal
    part, one output per input so counts and indices hold. A self-intersecting outline
    (simplification can make one) otherwise makes GEOS raise in a union or intersection."""
    geoms = np.asarray(geoms, dtype=object)
    for k in np.flatnonzero(~shapely.is_valid(geoms)):
        parts = [p for p in shapely.get_parts(shapely.make_valid(geoms[k]))
                 if p.geom_type in ('Polygon', 'MultiPolygon')]
        geoms[k] = shapely.union_all(parts) if parts else shapely.Polygon()
    return geoms


def match_polygons(pred, gt, iou_thr=POLYGON_MATCH_IOU):
    """One-to-one ``(pred_idx, gt_idx)`` of two shapely geometry arrays at IoU > *iou_thr*."""
    empty = np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    if not len(pred) or not len(gt):
        return empty
    pred_idx, gt_idx = shapely.STRtree(gt).query(pred, predicate='intersects')
    if not len(pred_idx):
        return empty
    inter = shapely.area(shapely.intersection(pred[pred_idx], gt[gt_idx]))
    iou = inter / (shapely.area(pred[pred_idx]) + shapely.area(gt[gt_idx]) - inter)
    taken_pred, taken_gt, out_p, out_g = set(), set(), [], []
    for k in np.argsort(-iou, kind='stable'):
        if iou[k] <= iou_thr:
            break
        if pred_idx[k] in taken_pred or gt_idx[k] in taken_gt:
            continue
        taken_pred.add(pred_idx[k])
        taken_gt.add(gt_idx[k])
        out_p.append(pred_idx[k])
        out_g.append(gt_idx[k])
    return np.asarray(out_p, dtype=int), np.asarray(out_g, dtype=int)


def match_points(pred_pts, gt_pts, dist_thr):
    """Optimal one-to-one matching within *dist_thr*: ``(gt_idx, pred_idx, dist)``.

    The most pairs first, then the smallest total distance. Hungarian per connected
    component of the candidate graph, which is exact and never builds a dense matrix over
    every point.
    """
    empty = np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0)
    if not len(pred_pts) or not len(gt_pts):
        return empty
    n_gt, n_pred = len(gt_pts), len(pred_pts)
    neighbours = cKDTree(gt_pts).query_ball_tree(cKDTree(pred_pts), dist_thr)
    rows = np.repeat(np.arange(n_gt), [len(n) for n in neighbours])
    if not len(rows):
        return empty
    cols = np.fromiter((j for ns in neighbours for j in ns), dtype=int, count=len(rows))
    dists = np.linalg.norm(gt_pts[rows] - pred_pts[cols], axis=1)
    graph = coo_matrix((np.ones(len(rows)), (rows, n_gt + cols)),
                       shape=(n_gt + n_pred, n_gt + n_pred))
    _, comp = connected_components(graph, directed=False)
    order = np.argsort(comp[rows], kind='stable')
    rows, cols, dists = rows[order], cols[order], dists[order]
    edge_comp = comp[rows]
    starts = np.flatnonzero(np.r_[True, edge_comp[1:] != edge_comp[:-1]])
    gi, pi, dd = [], [], []
    for lo, hi in zip(starts, np.r_[starts[1:], len(edge_comp)]):
        g_ids, g_pos = np.unique(rows[lo:hi], return_inverse=True)
        p_ids, p_pos = np.unique(cols[lo:hi], return_inverse=True)
        # a non-candidate pair costs more than any number of real matches it could displace
        cost = np.full((len(g_ids), len(p_ids)), dist_thr * (min(len(g_ids), len(p_ids)) + 2))
        cost[g_pos, p_pos] = dists[lo:hi]
        r, c = linear_sum_assignment(cost)
        keep = cost[r, c] <= dist_thr
        gi.append(g_ids[r[keep]])
        pi.append(p_ids[c[keep]])
        dd.append(cost[r, c][keep])
    return np.concatenate(gi), np.concatenate(pi), np.concatenate(dd)


def vector_counts(pred, gt, iou_thr=POLYGON_MATCH_IOU):
    """Object counters and set areas of two geometry arrays already in one metric CRS."""
    tp = len(match_polygons(pred, gt, iou_thr)[0])
    drawn = shapely.union_all(pred) if len(pred) else shapely.Polygon()
    marked = shapely.union_all(gt) if len(gt) else shapely.Polygon()
    common = shapely.intersection(drawn, marked).area
    return {'vec_tp': tp, 'vec_fp': len(pred) - tp, 'vec_fn': len(gt) - tp,
            'vec_inter': float(common), 'vec_union': float(drawn.area + marked.area - common)}


def _turns(ring):
    """Signed turn angle in degrees at every vertex of a closed ring ``(n, 2)``."""
    e_in = ring - np.roll(ring, 1, axis=0)
    e_out = np.roll(ring, -1, axis=0) - ring
    cross = e_in[:, 0] * e_out[:, 1] - e_in[:, 1] * e_out[:, 0]
    return np.degrees(np.arctan2(cross, (e_in * e_out).sum(axis=1)))


def polygon_corners(geom, min_turn_deg=MIN_TURN_DEG):
    """``(points (n, 2), turns (n,))``: the corners of every ring of a (multi)polygon.

    Rings are oriented with the polygon on their left, so a positive turn is a convex
    corner on the exterior and on a hole alike. One pass: removing a vertex straightens its
    neighbours, and iterating would erode a finely drawn curve. A ring with fewer than three
    corners keeps all its vertices.
    """
    pts, turns = [], []
    for poly in shapely.get_parts(geom):
        if poly.geom_type != 'Polygon' or poly.is_empty:
            continue
        poly = orient(poly, sign=1.0)
        for ring in [poly.exterior, *poly.interiors]:
            c = np.asarray(ring.coords)[:-1, :2]
            c = c[np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1) > 1e-9]
            if len(c) < 3:
                continue
            keep = np.abs(_turns(c)) >= min_turn_deg
            if keep.sum() >= 3:
                c = c[keep]
            pts.append(c)
            turns.append(_turns(c))
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(pts), np.concatenate(turns)


PRS_OUTS = ('prs_pairs', 'prs_gt_n', 'prs_crn_gt', 'prs_crn_pred', 'prs_crn_tp',
            'prs_credit', 'prs_dist_sum', 'prs_angle_sum')


def prs_counts(pred, gt, dist_thr=CORNER_DIST_M, iou_thr=POLYGON_MATCH_IOU,
               min_turn_deg=MIN_TURN_DEG):
    """Polygon Regularity counters of two geometry arrays already in one metric CRS."""
    out = dict.fromkeys(PRS_OUTS, 0)
    out.update(prs_credit=0.0, prs_dist_sum=0.0, prs_angle_sum=0.0, prs_gt_n=len(gt))
    pred_idx, gt_idx = match_polygons(pred, gt, iou_thr)
    out['prs_pairs'] = len(pred_idx)
    if not len(pred_idx):
        return out
    g_pts, g_turn, p_pts, p_turn = [], [], [], []
    for k, (i, j) in enumerate(zip(pred_idx, gt_idx)):
        origin = np.asarray(gt[j].centroid.coords[0][:2]) - (k * _PAIR_SPACING_M, 0.0)
        gp, gt_t = polygon_corners(gt[j], min_turn_deg)
        pp, pr_t = polygon_corners(pred[i], min_turn_deg)
        g_pts.append(gp - origin)
        p_pts.append(pp - origin)
        g_turn.append(gt_t)
        p_turn.append(pr_t)
    g_pts, p_pts = np.concatenate(g_pts), np.concatenate(p_pts)
    g_turn, p_turn = np.concatenate(g_turn), np.concatenate(p_turn)
    gi, pi, dist = match_points(p_pts, g_pts, dist_thr)
    ang = np.abs((g_turn[gi] - p_turn[pi] + 180.0) % 360.0 - 180.0)
    out.update(prs_crn_gt=len(g_pts), prs_crn_pred=len(p_pts), prs_crn_tp=len(gi),
               prs_credit=float(np.clip(1.0 - dist / dist_thr, 0.0, 1.0).sum()),
               prs_dist_sum=float(dist.sum()), prs_angle_sum=float(ang.sum()))
    return out
