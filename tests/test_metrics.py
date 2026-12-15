"""Unit tests of the metric functions on hand-built arrays and polygons."""
import numpy as np
import pytest
import shapely
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from roofbench import raster, vector
from roofbench.geo import ground_gsd
from roofbench.scoring import scores


def test_ground_gsd_undoes_web_mercator_inflation():
    assert ground_gsd(from_origin(400000, 6200000, 0.3, 0.3), 'EPSG:32637') == pytest.approx(0.3)
    # at ~55.75 N a 3857 "metre" is cos(lat) of a ground metre
    y = 7_510_000.0
    g = ground_gsd(from_origin(4_180_000, y, 0.597, 0.597), 'EPSG:3857')
    assert g == pytest.approx(0.597 * np.cos(np.deg2rad(55.75)), rel=0.01)


def _two_squares():
    m = np.zeros((40, 40), bool)
    m[5:15, 5:15] = True
    m[20:35, 20:35] = True
    return m


def test_pixel_and_boundary_of_a_perfect_mask():
    gt = _two_squares()
    assert raster.pixel_counts(gt, gt) == {'pxl_tp': int(gt.sum()), 'pxl_fp': 0, 'pxl_fn': 0}
    b = raster.boundary_counts(gt, gt, gsd=0.3)
    assert b['bnd_fp'] == b['bnd_fn'] == 0 and b['bnd_tp'] > 0


def test_boundary_scores_edges_not_interior():
    gt = np.zeros((60, 60), bool)
    gt[10:50, 10:50] = True
    shifted = np.roll(gt, 2, axis=1)            # edge 0.6 m off
    s = scores({**raster.pixel_counts(shifted, gt), **raster.boundary_counts(shifted, gt, 0.3),
                'obj_tp': 0, 'obj_fp': 0, 'obj_fn': 0, 'outline_ok': 0, 'outline_n': 0,
                'outline_ext_ok': 0, 'outline_ext_n': 0})
    assert s['boundary_IoU'] < s['pixel_IoU'] - 0.2


def test_boundary_of_an_empty_region_is_all_zero():
    z = np.zeros((10, 10), bool)
    assert raster.boundary_counts(z, z, 0.3) == {'bnd_tp': 0, 'bnd_fp': 0, 'bnd_fn': 0}


def test_instances_match_one_to_one_and_small_ones_drop():
    gt = _labels(_two_squares())
    pred = gt.copy()
    pred[0:3, 0:3] = 7                          # 9 px: below MIN_INSTANCE_PX
    pred, n = raster.relabel(pred, raster.MIN_INSTANCE_PX)
    assert n == 2
    pairs = raster.match_instances(gt, pred)
    assert raster.object_counts(gt, pred, pairs) == {'obj_tp': 2, 'obj_fp': 0, 'obj_fn': 0}


def _labels(mask):
    from scipy import ndimage as ndi
    return ndi.label(mask)[0]


def test_outline_fails_a_cut_wing_but_passes_a_small_shift():
    gt = np.zeros((60, 60), np.int64)
    gt[10:30, 10:50] = 1                        # a 6 x 12 m roof at 0.3 m
    near = np.roll(gt, 2, axis=1)               # 0.6 m off: within 1 m
    cut = gt.copy()
    cut[10:30, 40:50] = 0                       # far wing missing: 3 m
    for pred, expected in ((near, 1), (cut, 0)):
        pairs = raster.match_instances(gt, pred)
        assert raster.outline_counts(gt, pred, pairs, 0.3)['outline_ok'] == expected


def test_outline_ext_ignores_how_touching_roofs_are_split():
    gt_mask = np.zeros((40, 60), bool)
    gt_mask[10:30, 10:50] = True
    gt_labels = np.zeros((40, 60), np.int64)
    gt_labels[10:30, 10:29] = 1
    gt_labels[10:30, 30:50] = 2                 # one-pixel wall at column 29
    # the prediction draws the block as one blob: outline_ext does not care
    res = raster.outline_ext_counts(gt_mask, gt_mask, gt_labels, 0.3)
    assert res == {'outline_ext_ok': 2, 'outline_ext_n': 2}


SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
L_SHAPE = [(0, 0), (12, 0), (12, 5), (5, 5), (5, 12), (0, 12)]


def _prs(pred, gt):
    a = np.asarray([Polygon(p) if not isinstance(p, Polygon) else p for p in pred], dtype=object)
    b = np.asarray([Polygon(p) if not isinstance(p, Polygon) else p for p in gt], dtype=object)
    c = vector.prs_counts(a, b)
    s = scores({**dict.fromkeys(('pxl_tp', 'pxl_fp', 'pxl_fn', 'bnd_tp', 'bnd_fp', 'bnd_fn',
                                 'obj_tp', 'obj_fp', 'obj_fn', 'outline_ok', 'outline_n',
                                 'outline_ext_ok', 'outline_ext_n'), 0),
                **vector.vector_counts(a, b), **c})
    return c, s


def test_prs_of_an_exact_outline_is_one():
    c, s = _prs([L_SHAPE], [L_SHAPE])
    assert (c['prs_crn_gt'], c['prs_crn_pred'], c['prs_crn_tp']) == (6, 6, 6)
    assert s['PRS'] == pytest.approx(1.0)
    assert s['prs_angle_err_deg'] == pytest.approx(0.0)


def test_prs_credit_is_linear_in_distance():
    shifted = shapely.affinity.translate(Polygon(SQUARE), 0.3)
    _, s = _prs([shifted], [SQUARE])
    assert s['prs_recall'] == 1.0
    assert s['PRS'] == pytest.approx(0.7)
    assert s['prs_dist_m'] == pytest.approx(0.3)


def test_prs_ignores_collinear_clicks():
    noisy = [(0, 0), (5, 0.02), (10, 0), (10, 10), (5, 10), (0, 10)]
    c, s = _prs([SQUARE], [noisy])
    assert c['prs_crn_gt'] == 4 and s['PRS'] == pytest.approx(1.0, abs=1e-3)


def test_prs_charges_a_staircase():
    gt = [(0, 0), (10, 0), (10, 10)]
    stairs = [(0, 0), (10, 0), (10, 10)]
    x = 10.0
    while x > 0.25:
        stairs += [(x - 0.5, x), (x - 0.5, x - 0.5)]
        x -= 0.5
    pred = Polygon(stairs[:-1])
    assert pred.intersection(Polygon(gt)).area / pred.union(Polygon(gt)).area > 0.9
    _, s = _prs([pred], [gt])
    assert s['prs_vtx_ratio'] > 5 and s['PRS'] < 0.3


def test_prs_of_a_box_over_an_l():
    _, s = _prs([box(0, 0, 12, 12)], [L_SHAPE])
    assert s['prs_precision'] == pytest.approx(3 / 4)
    assert s['prs_recall'] == pytest.approx(3 / 6)
    assert s['PRS'] == pytest.approx(0.6)


def test_prs_never_borrows_a_neighbours_corners():
    left = Polygon(SQUARE)
    right = shapely.affinity.translate(left, 10.5)
    c, s = _prs([left], [left, right])
    assert c['prs_crn_gt'] == 4 and s['PRS'] == pytest.approx(1.0)
    assert s['prs_coverage'] == 0.5


def test_match_points_prefers_more_pairs_over_shorter_ones():
    gt = np.array([[0.0, 0.0], [1.6, 0.0]])
    pred = np.array([[0.8, 0.0], [2.4, 0.0]])
    gi, pi, d = vector.match_points(pred, gt, 1.0)
    assert len(gi) == 2


def test_invalid_polygon_is_repaired_not_fatal():
    import shapely
    from roofbench import vector
    bowtie = shapely.Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])     # self-intersecting
    square = shapely.box(0, 0, 10, 10)
    pred = vector.valid_polygons([bowtie, shapely.box(20, 0, 30, 10)])
    gt = vector.valid_polygons([square, shapely.box(40, 0, 50, 10)])
    assert len(pred) == 2 and shapely.is_valid(pred).all() and abs(pred[0].area - 50) < 1e-9
    vec = vector.vector_counts(pred, gt)
    assert (vec['vec_tp'], vec['vec_fp'], vec['vec_fn']) == (0, 2, 2)    # IoU 0.5 is not > 0.5
    assert abs(vec['vec_inter'] - 50) < 1e-6
