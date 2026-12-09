"""Ground truth built from rgb.tif + rt.geojson: grid, mask, instance split, markup cleanup."""
import os

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

from roofbench import Scene, groundtruth as gtm
from tests.conftest import roofs, write_scene


def test_native_grid_inside_the_window(scenes):
    s = scenes[0]
    assert (s.height, s.width) == (200, 200)
    assert not s.grid.resampled
    assert s.gsd_m == pytest.approx(0.3, rel=0.01)


def test_coarse_imagery_is_resampled_to_the_target(tmp_path):
    d = write_scene(str(tmp_path), 'coarse', roofs(), gsd=0.5, size=120)
    s = Scene('coarse', d)
    assert s.grid.resampled
    assert s.gsd_m == pytest.approx(0.3, rel=0.01)
    assert abs(s.height - 200) <= 1           # 120 px at 0.5 m is 200 px at 0.3 m
    assert s.image().shape == (3, s.height, s.width)
    assert s.gt_mask().shape == (s.height, s.width)


def test_touching_roofs_become_separate_instances(scenes):
    s = scenes[0]
    inst = s.gt_instances()
    assert inst.max() == 4                       # two touching boxes split, plus two more
    # the split costs only a thin line: almost every roof pixel keeps an instance
    assert (inst > 0).sum() > 0.9 * s.gt_mask().sum()


def test_instances_never_cover_nodata(scenes):
    s = scenes[1]
    assert not s.gt_instances()[:, :40].any()
    assert s.gt_mask()[:, :40].any()             # the mask itself is not cut


def test_markup_cleanup_explodes_and_drops_empty(tmp_path):
    path = os.path.join(str(tmp_path), 'rt.geojson')
    geoms = [MultiPolygon([box(0, 0, 0.0001, 0.0001), box(0.001, 0, 0.0011, 0.0001)]),
             Polygon(), None, box(0.002, 0, 0.0021, 0.0001)]
    gpd.GeoDataFrame(geometry=geoms, crs='EPSG:4326').to_file(path, driver='GeoJSON')
    polys = gtm.markup_polygons(path)
    assert len(polys) == 3 and all(g.geom_type == 'Polygon' for g in polys.geometry)
    assert len(gtm.markup_utm(path)) == 3


def test_an_empty_markup_scores_as_no_roofs(tmp_path):
    d = write_scene(str(tmp_path), 'empty', [])
    s = Scene('empty', d)
    assert not s.gt_mask().any() and s.gt_instances().max() == 0
    assert len(s.gt_polygons()) == 0


def test_remove_diagonal_connectivity_splits_corner_touches():
    x = np.array([[1, 1, 0, 0],
                  [1, 1, 0, 0],
                  [0, 0, 1, 1],
                  [0, 0, 1, 1]], np.uint8)
    out = gtm.remove_diagonal_connectivity(x)
    from scipy import ndimage as ndi
    assert ndi.label(out, np.ones((3, 3)))[1] == 2
