"""Synthetic scenes in the dataset's layout (``<scene>/rgb.tif`` + ``rt.geojson``)."""
import os

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely import affinity
from shapely.geometry import Polygon, box

from roofbench import Scene

CRS = 'EPSG:32637'
GSD = 0.3
X0, Y0 = 400_000.0, 6_200_000.0
H = W = 200


def roofs():
    """Two touching roofs, one free-standing, one L-shaped (metres from the corner)."""
    return [box(6, 6, 18, 18), box(18, 6, 30, 18),
            box(36, 30, 48, 42),
            Polygon([(6, 30), (24, 30), (24, 36), (12, 36), (12, 50), (6, 50)])]


def write_scene(root, name, polys, nodata_cols=0, gsd=GSD, size=H):
    """A scene directory: random RGB (optionally blank on the left) and the polygons."""
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    transform = from_origin(X0, Y0, gsd, gsd)
    img = np.random.default_rng(0).integers(20, 230, size=(3, size, size), dtype=np.uint8)
    if nodata_cols:
        img[:, :, :nodata_cols] = 0
    with rasterio.open(os.path.join(d, 'rgb.tif'), 'w', driver='GTiff', width=size, height=size,
                       count=3, dtype='uint8', transform=transform, crs=CRS) as dst:
        dst.write(img)
    # polygons are laid out in metres down from the top-left corner
    geoms = [affinity.translate(affinity.scale(p, 1, -1, origin=(0, 0)), X0, Y0) for p in polys]
    gpd.GeoDataFrame(geometry=geoms, crs=CRS).to_crs('EPSG:4326').to_file(
        os.path.join(d, 'rt.geojson'), driver='GeoJSON')
    return d


@pytest.fixture(scope='session')
def scenes_dir(tmp_path_factory):
    root = str(tmp_path_factory.mktemp('scenes'))
    write_scene(root, 'a', roofs())
    write_scene(root, 'b', roofs()[:2], nodata_cols=40)
    write_scene(root, 'c', roofs()[2:])
    return root


@pytest.fixture
def scenes(scenes_dir):
    return [Scene(n, os.path.join(scenes_dir, n)) for n in ('a', 'b', 'c')]
