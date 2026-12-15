"""Scoring grid, model input and rooftop ground truth of one scene, from ``rgb.tif`` + ``rt.geojson``.

Everything a score depends on is decided here, the same way for every model:

**Grid.** A scene is scored at its native resolution when its ground sample distance (GSD,
measured geodesically at the image centre) lies within ``TARGET_GSD_M ± GSD_TOLERANCE_M``
(0.18–0.42 m). Otherwise the image is resampled to 0.30 m with a Lanczos filter, keeping its
CRS. The model sees the image on this grid, and the ground truth is rasterized onto it.

**Markup.** ``rt.geojson`` is taken to its UTM zone, made valid, exploded into single
polygons (empty and null geometries dropped), simplified at 5 cm and made valid again. This
removes digitising noise without moving any edge more than 5 cm. The cleaned polygons are
rasterized (pixel centres inside a polygon) into the rooftop mask.

**Instances.** Touching roofs would be one blob in the mask. To split them, the outline of
every polygon is buffered by ``CONTOUR_BUFFER_M`` (0.3 m) each side, roof pixels away from
any outline seed one marker per roof, and a watershed regrows the markers over the roof
mask, leaving a one-pixel line between neighbours. This is done after nodata is cut from
the mask, so the instances describe only what the image shows.

**Polygons** for the vector metrics are the markup made valid and exploded into single
polygons (not simplified), in their own CRS.
"""
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from roofbench.geo import geodesic_gsd

TARGET_GSD_M = 0.3
GSD_TOLERANCE_M = 0.12
SIMPLIFY_M = 0.05
CONTOUR_BUFFER_M = 0.3


@dataclass(frozen=True)
class Grid:
    """The raster grid a scene is scored on."""
    transform: Affine
    crs: object
    height: int
    width: int
    source_gsd: float
    gsd: float

    @property
    def resampled(self) -> bool:
        return self.gsd != self.source_gsd


def scoring_grid(image_path, target_gsd=TARGET_GSD_M, tolerance=GSD_TOLERANCE_M) -> Grid:
    """The grid of *image_path*: native inside the GSD window, rescaled to *target_gsd* outside."""
    with rasterio.open(image_path) as src:
        transform, width, height, crs = src.transform, src.width, src.height, src.crs
        b = src.bounds
        source_gsd = geodesic_gsd(src.transform, crs, (b.left + b.right) / 2, (b.top + b.bottom) / 2)
    gsd = source_gsd
    if abs(source_gsd - target_gsd) > tolerance:
        scale = source_gsd / target_gsd
        width, height = int(width * scale), int(height * scale)
        transform = transform * Affine.scale(1 / scale, 1 / scale)
        gsd = source_gsd / scale
    return Grid(transform, crs, height, width, source_gsd, gsd)


def read_image(image_path, grid: Grid) -> np.ndarray:
    """``(3, H, W)`` uint8 RGB on *grid* (Lanczos when the grid is not the file's own)."""
    with rasterio.open(image_path) as src:
        if (src.height, src.width) != (grid.height, grid.width):
            data = src.read(out_shape=(src.count, grid.height, grid.width),
                            resampling=Resampling.lanczos)
        else:
            data = src.read()
    return np.ascontiguousarray(data[:3])


def _explode(g):
    if isinstance(g, (shapely.GeometryCollection, shapely.MultiPolygon, shapely.MultiLineString)):
        return [p for part in g.geoms for p in _explode(part)]
    return [g]


def _clean(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Make valid, explode into single parts, drop null and empty, drop repeated points."""
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs)
    parts = [p for g in gdf.geometry.make_valid() if g is not None for p in _explode(g)]
    parts = [p for p in parts if p is not None and not p.is_empty]

    def dedupe(g):
        try:
            return shapely.remove_repeated_points(g, tolerance=0.0)
        except Exception:
            return g
    return gpd.GeoDataFrame(geometry=[dedupe(p) for p in parts], crs=gdf.crs)


def _polygons_only(gdf):
    return gdf[gdf.geometry.map(lambda g: isinstance(g, shapely.Polygon))].reset_index(drop=True)


def markup_polygons(path) -> gpd.GeoDataFrame:
    """The markup as single valid polygons in the file's CRS — what the vector metrics score."""
    return _polygons_only(_clean(gpd.read_file(path)))


def markup_utm(path) -> gpd.GeoDataFrame:
    """The markup in its UTM zone, cleaned and simplified — what the rasters are built from."""
    raw = gpd.read_file(path)
    if raw.empty:
        return raw
    data = _polygons_only(_clean(raw.to_crs(raw.estimate_utm_crs())))
    if data.empty:
        return data
    data = data.copy()
    data['geometry'] = data.geometry.simplify(SIMPLIFY_M, preserve_topology=True)
    return _clean(data)


def _burn(geometries, grid: Grid) -> np.ndarray:
    shapes = [(g, 1) for g in geometries if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros((grid.height, grid.width), np.uint8)
    return rasterize(shapes, out_shape=(grid.height, grid.width), transform=grid.transform,
                     dtype=np.uint8)


def roof_mask(markup: gpd.GeoDataFrame, grid: Grid) -> np.ndarray:
    """Boolean rooftop mask: pixels whose centre lies in a polygon."""
    if markup.empty:
        return np.zeros((grid.height, grid.width), bool)
    return _burn(markup.to_crs(grid.crs).geometry, grid) > 0


def roof_outlines(markup: gpd.GeoDataFrame, grid: Grid, buffer_m=CONTOUR_BUFFER_M) -> np.ndarray:
    """Every polygon ring, buffered by *buffer_m* metres each side, as a boolean raster."""
    if markup.empty:
        return np.zeros((grid.height, grid.width), bool)
    rings = [r for poly in markup.geometry for r in [poly.exterior, *poly.interiors]]
    lines = gpd.GeoSeries(rings, crs=markup.crs)
    if buffer_m > 0:
        lines = lines.buffer(buffer_m, resolution=16)
    return _burn(lines.to_crs(grid.crs), grid) > 0


def remove_diagonal_connectivity(x: np.ndarray) -> np.ndarray:
    """Zero pixels that connect two regions only diagonally, so 4-connected labels split there."""
    x = x.astype(np.uint8)
    k1 = np.array([[1, -1], [-1, 1]], dtype=np.int16)
    k2 = k1[::-1]
    c1 = (ndi.convolve(x.astype(np.int16), k1, mode='wrap') == 2).astype(np.uint8)
    c2 = (ndi.convolve(x.astype(np.int16), k2, mode='wrap') == 2).astype(np.uint8)
    out = x.copy()
    out *= (1 - c1)
    out *= (1 - np.roll(c2, -1, axis=0))
    return out


def split_roofs(mask: np.ndarray, outlines: np.ndarray) -> np.ndarray:
    """Touching roofs separated: a watershed from the roof pixels off every outline.

    Returns a binary mask with a one-pixel gap between neighbouring roofs. Every roof keeps
    its marker, however small: nothing is filtered, so no ground-truth roof can vanish.
    """
    semantic = mask.astype(np.int16)
    markers, _ = ndi.label(np.clip(semantic - outlines.astype(np.int16), 0, 1))
    grown = watershed(~semantic.astype(bool), markers=markers, mask=semantic,
                      watershed_line=True)
    return remove_diagonal_connectivity((grown > 0).astype(np.uint8)).astype(bool)


def roof_instances(mask: np.ndarray, outlines: np.ndarray) -> np.ndarray:
    """``(H, W)`` int roof instances, ``1..n`` (4-connected components of the split)."""
    labels, _ = ndi.label(split_roofs(mask, outlines))
    return labels
