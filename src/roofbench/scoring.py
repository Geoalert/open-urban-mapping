"""From one region's prediction to counters, and from summed counters to scores."""
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from roofbench import raster, vector
from roofbench.geo import centre_gsd, ground_gsd

RASTER_OUTS = ('pxl_tp', 'pxl_fp', 'pxl_fn', 'bnd_tp', 'bnd_fp', 'bnd_fn',
               'obj_tp', 'obj_fp', 'obj_fn', 'outline_ok', 'outline_n',
               'outline_ext_ok', 'outline_ext_n')
VECTOR_OUTS = ('vec_tp', 'vec_fp', 'vec_fn', 'vec_inter', 'vec_union') + vector.PRS_OUTS


@dataclass
class Prediction:
    """What a model returns for one scene.

    ``instances``: ``(H, W)`` integer array on the region's grid, ``0`` for background and
    one positive id per rooftop. A boolean (or 0/1) array is read as a plain rooftop mask
    whose 4-connected components are the instances.

    ``polygons``: optional ``GeoDataFrame`` of rooftop polygons, one row per building. With
    a CRS it is reprojected as needed; without one its coordinates are taken as pixel
    ``(col, row)`` on the region's grid. Only these are scored by the ``vector`` and
    ``regularization`` metrics.
    """

    instances: np.ndarray
    polygons: Optional[Any] = None


def as_prediction(output) -> Prediction:
    """A model's return value as a :class:`Prediction`.

    Accepts a ``Prediction``, an array, an ``(array, polygons)`` tuple or a dict with
    ``instances`` (and optionally ``polygons``).
    """
    if isinstance(output, Prediction):
        return output
    if isinstance(output, dict):
        return Prediction(output['instances'], output.get('polygons'))
    if isinstance(output, (tuple, list)):
        if len(output) != 2:
            raise TypeError(f'a model returning a tuple must return (instances, polygons), '
                            f'got {len(output)} items')
        return Prediction(*output)
    return Prediction(output)


def instance_labels(instances, valid, min_size=raster.MIN_INSTANCE_PX):
    """``(semantic mask, instance labels 1..n)`` from a model's ``instances`` array."""
    a = np.asarray(instances)
    if a.dtype == bool or (np.issubdtype(a.dtype, np.integer) and a.max(initial=0) <= 1):
        semantic = a.astype(bool)
        labels, _ = ndi.label(semantic)
    elif np.issubdtype(a.dtype, np.integer):
        if a.min(initial=0) < 0:
            raise ValueError('instance ids must be >= 0')
        labels = a.astype(np.int64)
        semantic = labels > 0
    else:
        raise TypeError(f'instances must be an integer or boolean array, got {a.dtype}; '
                        'threshold probabilities before returning them')
    semantic = semantic & valid
    labels = np.where(valid, labels, 0)
    labels, _ = raster.relabel(labels, min_size)
    return semantic, labels


def georeferenced(gdf, region):
    """*gdf* (a GeoDataFrame, or a sequence of geometries) with empty geometries dropped and
    a CRS: pixel coordinates are mapped through the scene's transform if it has none."""
    import geopandas as gpd
    if gdf is None:
        return None
    if not isinstance(gdf, gpd.GeoDataFrame):
        gdf = gpd.GeoDataFrame(geometry=list(gdf))
    if gdf.crs is None:
        t = region.transform
        gdf = gdf.set_geometry(gdf.geometry.affine_transform([t.a, t.b, t.d, t.e, t.c, t.f]),
                               crs=region.crs)
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]


def _metric_geometries(gdf, region, utm):
    """Polygons of *gdf* as a shapely array in *utm*, invalid ones repaired."""
    gdf = georeferenced(gdf, region)
    if gdf is None or len(gdf) == 0:
        return np.zeros(0, dtype=object)
    return vector.valid_polygons(list(gdf.to_crs(utm).geometry))


def score_scene(region, prediction: Prediction, image: Optional[np.ndarray] = None):
    """Every counter of one scene (a :class:`~roofbench.dataset.Scene`)."""
    image = region.image() if image is None else image
    h, w = image.shape[1:]
    inst = np.asarray(prediction.instances)
    if inst.shape != (h, w):
        raise ValueError(f'{region.id}: instances are {inst.shape}, the scene is {(h, w)} '
                         '(H, W) — predict on the image as given, at its own grid')
    valid = image.any(axis=0)
    pred, pred_labels = instance_labels(inst, valid)
    gt = region.gt_mask() & valid
    gt_labels = region.gt_instances()

    transform, crs = region.transform, region.crs
    gsd_ground = ground_gsd(transform, crs)
    out = {}
    out.update(raster.pixel_counts(pred, gt))
    out.update(raster.boundary_counts(pred, gt, centre_gsd(transform, crs, h, w)))
    pairs = raster.match_instances(gt_labels, pred_labels)
    out.update(raster.object_counts(gt_labels, pred_labels, pairs))
    out.update(raster.outline_counts(gt_labels, pred_labels, pairs, gsd_ground))
    out.update(raster.outline_ext_counts(pred, gt, gt_labels, gsd_ground))

    if prediction.polygons is not None:
        gt_poly = region.gt_polygons()
        utm = region.utm_crs()
        pred_geoms = _metric_geometries(prediction.polygons, region, utm)
        gt_geoms = _metric_geometries(gt_poly, region, utm)
        out.update(vector.vector_counts(pred_geoms, gt_geoms))
        out.update(vector.prs_counts(pred_geoms, gt_geoms))
    return out


def _ratio(num, den, empty=0.0):
    return float(num) / float(den) if den > 0 else empty


def scores(row) -> dict:
    """Scores from one row of counters — a region's, or a sum over regions.

    Precision, recall, IoU and F1 are 0 when undefined (nothing predicted, nothing to
    find); the outline shares and the PRS readouts are NaN, since there is nothing they
    could have measured.
    """
    nan = float('nan')
    out = {}

    def prf(prefix, tp, fp, fn, main):
        out[f'{prefix}_precision'] = _ratio(tp, tp + fp)
        out[f'{prefix}_recall'] = _ratio(tp, tp + fn)
        if main == 'IoU':
            out[f'{prefix}_IoU'] = _ratio(tp, tp + fp + fn)
        else:
            out[f'{prefix}_F1'] = _ratio(tp, tp + (fp + fn) / 2)

    prf('pixel', row['pxl_tp'], row['pxl_fp'], row['pxl_fn'], 'IoU')
    prf('boundary', row['bnd_tp'], row['bnd_fp'], row['bnd_fn'], 'IoU')
    prf('object', row['obj_tp'], row['obj_fp'], row['obj_fn'], 'F1')
    tol = f'{raster.OUTLINE_TOL_M:g}m'
    out[f'outline_acc_{tol}'] = _ratio(row['outline_ok'], row['outline_n'], nan)
    out[f'outline_ext_acc_{tol}'] = _ratio(row['outline_ext_ok'], row['outline_ext_n'], nan)

    if 'vec_tp' in row and not pd.isna(row['vec_tp']):
        prf('vector', row['vec_tp'], row['vec_fp'], row['vec_fn'], 'F1')
        out['vector_IoU'] = _ratio(row['vec_inter'], row['vec_union'], nan)
        n_crn = row['prs_crn_gt'] + row['prs_crn_pred']
        tp = row['prs_crn_tp']
        out['PRS'] = _ratio(2.0 * row['prs_credit'], n_crn, nan)
        out['prs_precision'] = _ratio(tp, row['prs_crn_pred'], nan)
        out['prs_recall'] = _ratio(tp, row['prs_crn_gt'], nan)
        out['prs_dist_m'] = _ratio(row['prs_dist_sum'], tp, nan)
        out['prs_angle_err_deg'] = _ratio(row['prs_angle_sum'], tp, nan)
        out['prs_vtx_ratio'] = _ratio(row['prs_crn_pred'], row['prs_crn_gt'], nan)
        out['prs_coverage'] = _ratio(row['prs_pairs'], row['prs_gt_n'], nan)
    return out


ALL = 'ALL'


def summarize(per_scene: pd.DataFrame, by: Optional[str] = None) -> pd.DataFrame:
    """Pooled scores: counters summed, scores derived from the sums.

    One ``ALL`` row over every scene, preceded by one row per value of column *by* (e.g.
    ``continent``) when given.
    """
    counters = [c for c in RASTER_OUTS + VECTOR_OUTS if c in per_scene.columns]
    groups = ([(str(k), sub) for k, sub in per_scene.groupby(by, sort=False)] if by else [])
    groups.append((ALL, per_scene))
    rows = []
    for name, sub in groups:
        row = {'group': name, 'scenes': len(sub)}
        row.update({c: sub[c].sum() for c in counters})
        row.update(scores(row))
        rows.append(row)
    return pd.DataFrame(rows)
