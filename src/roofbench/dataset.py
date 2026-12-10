"""The benchmark scenes: where they come from and how a scene is read.

There are two benchmarks, each a Hugging Face dataset (:data:`DATASETS`): ``satellite``
(``Geoalert/Geoalert_satellite_buildings``, the default) and ``aerial``
(``Geoalert/Geoalert_aerial_buildings``). Both hold one directory per scene with
``rgb.tif`` (RGB GeoTIFF, uint8, nodata = 0) and ``rt.geojson`` (building polygons), and
both are scored with the same protocol.
"""
import csv
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roofbench import groundtruth as gtm

IMAGE, MARKUP = 'rgb.tif', 'rt.geojson'


@dataclass(frozen=True)
class Dataset:
    """One benchmark: its Hugging Face dataset and its scenes."""
    name: str
    repo: str
    scenes: Tuple[str, ...]


DATASETS: Dict[str, Dataset] = {d.name: d for d in (
    Dataset('satellite', 'Geoalert/Geoalert_satellite_buildings',
            ('Abu-Dhabi', 'Cairo_0', 'Casablanca_3', 'Huston_3', 'Kham_Riang', 'Miri', 'Mytishi_0',
             'Mytishi_1', 'Mytishi_2', 'Noida', 'Rigaud_1', 'Rigaud_2', 'Riyadh_3', 'Tangshan',
             'Thane', 'Zeneta_7', 'Zeneta_8')),
    # Region numbers are the source benchmark's, so some are skipped.
    Dataset('aerial', 'Geoalert/Geoalert_aerial_buildings',
            ('0', '2', '6', '7', '8', '9', '10', '13', '14', '16', '20', '21')),
)}
DEFAULT_DATASET = 'satellite'

#: The default (satellite) benchmark's repository and scenes.
HF_REPO = DATASETS[DEFAULT_DATASET].repo
SCENES = DATASETS[DEFAULT_DATASET].scenes


def get_dataset(dataset) -> Dataset:
    """A :class:`Dataset` from itself or its name."""
    if isinstance(dataset, Dataset):
        return dataset
    try:
        return DATASETS[dataset]
    except KeyError:
        raise ValueError(f'unknown dataset {dataset!r}; choose one of {sorted(DATASETS)}') from None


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
    """``metadata.csv`` of a dataset copy, keyed by scene (its ``scene`` or ``region`` column)."""
    path = os.path.join(root, 'metadata.csv')
    if not os.path.isfile(path):
        return {}
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    key = next((k for k in ('scene', 'region') if rows and k in rows[0]), None)
    return {row[key]: row for row in rows} if key else {}


def _has_scene(root, name):
    return all(os.path.isfile(os.path.join(root, name, f)) for f in (IMAGE, MARKUP))


def _check_names(names, ds: Dataset):
    unknown = [n for n in names if n not in ds.scenes]
    if unknown:
        raise ValueError(f'unknown scene(s) {unknown}; the {ds.name} benchmark has '
                         f'{list(ds.scenes)}')


def load_scenes(root: str, scenes: Optional[Sequence[str]] = None,
                dataset=DEFAULT_DATASET) -> List[Scene]:
    """The scenes of *dataset* under *root* (a copy of it), all of them unless narrowed.

    A requested scene that is missing is an error: a benchmark run that quietly
    scored fewer scenes would not be comparable with anything.
    """
    ds = get_dataset(dataset)
    names = list(scenes) if scenes else list(ds.scenes)
    _check_names(names, ds)
    missing = [n for n in names if not _has_scene(root, n)]
    if missing:
        hint = 'fetch them with `roofbench download`'
        if len(missing) == len(names):
            other = [d.name for d in DATASETS.values()
                     if d.name != ds.name and any(_has_scene(root, n) for n in d.scenes)]
            if other:
                hint = f'{root} holds the {other[0]} benchmark: pass dataset={other[0]!r}'
        raise FileNotFoundError(f'{root}: missing {missing} (each needs {IMAGE} and {MARKUP}); '
                                + hint)
    meta = read_metadata(root)
    return [Scene(n, os.path.join(root, n), meta.get(n)) for n in names]


def hf_token() -> Optional[str]:
    """A Hugging Face token, for a dataset that is private or gated: ``HF_TOKEN``, else
    the login ``huggingface_hub`` stored (``huggingface-cli login``), if it is installed."""
    token = os.environ.get('HF_TOKEN')
    if token:
        return token
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    return get_token()


RETRIES = 3


def _fetch(url, headers, path):
    """*url* into *path*, checked against its ``Content-Length``: a connection that drops
    mid-file ends ``read()`` early without an error, and would leave a truncated file."""
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r, \
            open(path, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 22)
        expected = r.headers.get('Content-Length')
    got = os.path.getsize(path)
    if expected is not None and got != int(expected):
        raise IOError(f'got {got} of {expected} bytes')


def _url(repo, path):
    return f'https://huggingface.co/datasets/{repo}/resolve/main/{path}'


def download(dest: str, scenes: Optional[Sequence[str]] = None, force: bool = False,
             progress: bool = True, dataset=DEFAULT_DATASET) -> str:
    """Fetch the scenes of *dataset* (and its ``metadata.csv``) into *dest*.

    Files already there are kept unless *force*; a file is written only once it has arrived
    whole, so an interrupted download leaves nothing half-written behind. A token from
    :func:`hf_token` is sent when there is one.
    """
    ds = get_dataset(dataset)
    names = list(scenes) if scenes else list(ds.scenes)
    _check_names(names, ds)
    token = hf_token()
    headers = {'Authorization': f'Bearer {token}'} if token else {}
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
            for attempt in range(1, RETRIES + 1):
                try:
                    _fetch(_url(ds.repo, rel), headers, tmp)
                    break
                except urllib.error.HTTPError:
                    raise
                except IOError as e:     # a dropped connection: start the file again
                    if attempt == RETRIES:
                        raise IOError(f'{rel}: {e} (after {RETRIES} attempts)') from None
                    if progress:
                        print(f'  {e}; retrying', flush=True)
            os.replace(tmp, target)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise PermissionError(
                    f'{ds.repo}: access refused (HTTP {e.code}). The dataset needs a Hugging Face '
                    'account with access to it: set HF_TOKEN, or run `huggingface-cli login`'
                    + (' (the token sent was refused)' if token else '')) from None
            raise
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return dest
