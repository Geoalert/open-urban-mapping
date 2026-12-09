"""The benchmark scenes: where they come from and how a scene is read.

The data is the Hugging Face dataset ``Geoalert/Geoalert_satellite_buildings``: one
directory per scene holding ``rgb.tif`` (RGB GeoTIFF, uint8, nodata = 0) and ``rt.geojson``
(building polygons).
"""
import csv
import os
import shutil
import tempfile
import urllib.request
from functools import cached_property
from typing import Dict, List, Optional, Sequence

import numpy as np

from roofbench import groundtruth as gtm

HF_REPO = 'Geoalert/Geoalert_satellite_buildings'
IMAGE, MARKUP = 'rgb.tif', 'rt.geojson'

#: The scenes of the benchmark.
SCENES = ('Abu-Dhabi', 'Cairo_0', 'Casablanca_3', 'Huston_3', 'Kham_Riang', 'Miri', 'Mytishi_0',
          'Mytishi_1', 'Mytishi_2', 'Noida', 'Rigaud_1', 'Rigaud_2', 'Riyadh_3', 'Tangshan',
          'Thane', 'Zeneta_7', 'Zeneta_8')


class Scene:
    """One scene: its image on the scoring grid and its ground truth, computed on first use.

    *directory* holds ``rgb.tif`` and ``rt.geojson``. Reading is lazy and cached on the
    object, so a scene costs memory only while it is being scored.
    """

    def __init__(self, name: str, directory: str, info: Optional[dict] = None,
                 target_gsd=gtm.TARGET_GSD_M, gsd_tolerance=gtm.GSD_TOLERANCE_M):
        self.name = name
        self.dir = directory
        self.info = info or {}
        self._window = (target_gsd, gsd_tolerance)

    def __repr__(self):
        return f'Scene({self.name!r}, {self.dir!r})'

    @property
    def id(self) -> str:
        return self.name

    def path(self, filename: str) -> str:
        return os.path.join(self.dir, filename)

    @cached_property
    def grid(self) -> gtm.Grid:
        return gtm.scoring_grid(self.path(IMAGE), *self._window)

    transform = property(lambda self: self.grid.transform)
    crs = property(lambda self: self.grid.crs)
    height = property(lambda self: self.grid.height)
    width = property(lambda self: self.grid.width)
    gsd_m = property(lambda self: self.grid.gsd)

    @cached_property
    def _image(self) -> np.ndarray:
        img = gtm.read_image(self.path(IMAGE), self.grid)
        img.setflags(write=False)
        return img

    def image(self) -> np.ndarray:
        """``(3, H, W)`` uint8 RGB on the scoring grid. Pixels with all bands 0 are nodata."""
        return self._image

    def valid(self) -> np.ndarray:
        """``(H, W)`` bool: pixels with imagery."""
        return self._image.any(axis=0)

    @cached_property
    def _markup_utm(self):
        return gtm.markup_utm(self.path(MARKUP))

    @cached_property
    def _mask(self) -> np.ndarray:
        return gtm.roof_mask(self._markup_utm, self.grid)

    def gt_mask(self) -> np.ndarray:
        """``(H, W)`` bool rooftop mask, not yet cut to the valid pixels."""
        return self._mask

    @cached_property
    def _instances(self) -> np.ndarray:
        cut = self._mask & self.valid()
        return gtm.roof_instances(cut, gtm.roof_outlines(self._markup_utm, self.grid))

    def gt_instances(self) -> np.ndarray:
        """``(H, W)`` int roof instances on the valid pixels: 0 none, 1..n one per roof."""
        return self._instances

    @cached_property
    def _polygons(self):
        return gtm.markup_polygons(self.path(MARKUP))

    def gt_polygons(self):
        """The rooftop polygons (single, valid) as a ``GeoDataFrame`` in the file's CRS."""
        return self._polygons

    def utm_crs(self):
        """The metric CRS the vector metrics use: the UTM zone of the markup."""
        poly = self._polygons
        if len(poly):
            return poly.estimate_utm_crs()
        import geopandas as gpd
        from shapely.geometry import Point
        x, y = self.transform * (self.width / 2, self.height / 2)
        return gpd.GeoSeries([Point(x, y)], crs=self.crs).estimate_utm_crs()

    def release(self):
        """Drop everything cached for this scene."""
        for key in ('_image', '_markup_utm', '_mask', '_instances', '_polygons'):
            self.__dict__.pop(key, None)


def read_metadata(root) -> Dict[str, dict]:
    path = os.path.join(root, 'metadata.csv')
    if not os.path.isfile(path):
        return {}
    with open(path, newline='', encoding='utf-8') as f:
        return {row['scene']: row for row in csv.DictReader(f)}


def load_scenes(root: str, scenes: Optional[Sequence[str]] = None) -> List[Scene]:
    """The benchmark scenes under *root* (a copy of the dataset), all 17 unless narrowed.

    A requested scene that is missing is an error: a benchmark run that quietly
    scored fewer scenes would not be comparable with anything.
    """
    names = list(scenes) if scenes else list(SCENES)
    unknown = [n for n in names if n not in SCENES]
    if unknown:
        raise ValueError(f'unknown scene(s) {unknown}; the benchmark has {sorted(SCENES)}')
    missing = [n for n in names
               if not all(os.path.isfile(os.path.join(root, n, f)) for f in (IMAGE, MARKUP))]
    if missing:
        raise FileNotFoundError(f'{root}: missing {missing} (each needs {IMAGE} and {MARKUP}); '
                                'fetch them with `roofbench download`')
    meta = read_metadata(root)
    return [Scene(n, os.path.join(root, n), meta.get(n)) for n in names]


def _url(path):
    return f'https://huggingface.co/datasets/{HF_REPO}/resolve/main/{path}'


def download(dest: str, scenes: Optional[Sequence[str]] = None, force: bool = False,
             progress: bool = True) -> str:
    """Fetch the scenes (and ``metadata.csv``) into *dest*.

    Files already there are kept unless *force*; a file is written only once it has arrived
    whole, so an interrupted download leaves nothing half-written behind.
    """
    names = list(scenes) if scenes else list(SCENES)
    unknown = [n for n in names if n not in SCENES]
    if unknown:
        raise ValueError(f'unknown scene(s) {unknown}; the benchmark has {sorted(SCENES)}')
    os.makedirs(dest, exist_ok=True)
    jobs = ['metadata.csv'] + [f'{n}/{f}' for n in names for f in (IMAGE, MARKUP)]
    for rel in jobs:
        target = os.path.join(dest, *rel.split('/'))
        if os.path.isfile(target) and not force:
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if progress:
            print(f'downloading {rel} ...', flush=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(target), suffix='.part')
        os.close(fd)
        try:
            with urllib.request.urlopen(_url(rel)) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 22)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return dest
