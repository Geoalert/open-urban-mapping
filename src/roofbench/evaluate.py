"""Run a model over the benchmark scenes and score it."""
import inspect
import json
import os
import platform
import time
from datetime import datetime, timezone
from typing import Callable, Optional, Sequence, Tuple

import pandas as pd

from roofbench import __version__
from roofbench.dataset import DEFAULT_DATASET, get_dataset, load_scenes
from roofbench.groundtruth import CONTOUR_BUFFER_M, GSD_TOLERANCE_M, TARGET_GSD_M
from roofbench.scoring import as_prediction, georeferenced, score_scene, scores, summarize

Model = Callable  # (image (3, H, W) uint8[, scene]) -> instances | (instances, polygons)
META_COLUMNS = ('city', 'location', 'country', 'continent', 'setting')


def _takes_scene(model) -> bool:
    """Whether *model* accepts a second positional argument (the scene)."""
    try:
        params = list(inspect.signature(model).parameters.values())
    except (TypeError, ValueError):
        return True
    if any(p.kind == p.VAR_POSITIONAL for p in params):
        return True
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2


def evaluate(model: Model, data_root, scenes: Optional[Sequence[str]] = None,
             out_dir: Optional[str] = None, name: str = 'model',
             group_by: Optional[str] = None,
             polygons_dir: Optional[str] = None,
             dataset=DEFAULT_DATASET,
             progress: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score *model* on the benchmark at *data_root* (a copy of the Hugging Face dataset
    *dataset*: ``'satellite'``, the default, or ``'aerial'``).

    *model* is called once per scene with the whole image, ``(3, H, W)`` uint8 RGB on the
    scoring grid, and — if it takes a second positional argument — the
    :class:`~roofbench.dataset.Scene` (``transform``, ``crs`` and ``gsd_m`` are what
    georeferenced output needs). It returns the rooftop instances ``(H, W)``, optionally
    with polygons; see :class:`~roofbench.scoring.Prediction`.

    Returns ``(per_scene, summary)``: counters and scores per scene, and pooled scores over
    all scenes (``ALL``), with a row per *group_by* value (``continent``, ``country``, ...)
    before it when given. With *out_dir*, writes ``{name}_scenes.csv``,
    ``{name}_summary.csv`` and ``{name}_run.json`` there. With *polygons_dir*, writes the
    polygons the model returned there, one ``{scene}.geojson`` per scene in WGS 84.

    *data_root* may also be a list of :class:`~roofbench.dataset.Scene` — to score scenes of
    your own with the same protocol. Results on those are not benchmark results.
    """
    ds = get_dataset(dataset)
    selected = (load_scenes(data_root, scenes, ds) if isinstance(data_root, (str, os.PathLike))
                else list(data_root))
    call = (lambda img, s: model(img, s)) if _takes_scene(model) else (lambda img, s: model(img))

    rows, with_polygons = [], None
    for k, scene in enumerate(selected, 1):
        t0 = time.perf_counter()
        image = scene.image()
        prediction = as_prediction(call(image, scene))
        has = prediction.polygons is not None
        if with_polygons is None:
            with_polygons = has
        elif has != with_polygons:
            raise ValueError(f'{scene.name}: polygons returned for some scenes and not for '
                             'others; the vector metrics need them everywhere or nowhere')
        counts = score_scene(scene, prediction, image=image)
        if polygons_dir and has:
            write_polygons(os.path.join(polygons_dir, f'{scene.name}.geojson'),
                           georeferenced(prediction.polygons, scene))
        meta = {c: scene.info.get(c) for c in META_COLUMNS if c in scene.info}
        rows.append({'scene': scene.name, **meta, 'gsd_m': round(scene.gsd_m, 4),
                     **counts, **scores(counts)})
        scene.release()
        if progress:
            print(f'[{k}/{len(selected)}] {scene.name}: IoU {rows[-1]["pixel_IoU"]:.3f}, '
                  f'object F1 {rows[-1]["object_F1"]:.3f} ({time.perf_counter() - t0:.1f} s)',
                  flush=True)

    per_scene = pd.DataFrame(rows)
    summary = summarize(per_scene, by=group_by)
    if out_dir:
        own = not isinstance(data_root, (str, os.PathLike))
        write_results(out_dir, name, per_scene, summary, with_polygons,
                      dataset=None if own else ds.repo)
    return per_scene, summary


def write_polygons(path, gdf):
    """*gdf*'s geometries as GeoJSON in WGS 84, to 7 decimals (about 1 cm)."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    gdf = gdf[[gdf.geometry.name]].to_crs(4326).reset_index(drop=True)
    tmp = path + '.part'
    gdf.to_file(tmp, driver='GeoJSON', COORDINATE_PRECISION=7)
    os.replace(tmp, path)


def run_record(name, scenes, with_polygons, dataset=get_dataset(DEFAULT_DATASET).repo) -> dict:
    """What a result was computed on and with — enough to say whether two results compare.
    *dataset* is the Hugging Face repository scored, or None for scenes of one's own."""
    return {
        'model': name,
        'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'roofbench': __version__,
        'dataset': dataset,
        'scenes': list(scenes),
        'protocol': {'target_gsd_m': TARGET_GSD_M, 'gsd_tolerance_m': GSD_TOLERANCE_M,
                     'contour_buffer_m': CONTOUR_BUFFER_M},
        'vector_metrics': bool(with_polygons),
        'python': platform.python_version(),
    }


def write_results(out_dir, name, per_scene, summary, with_polygons,
                  dataset=get_dataset(DEFAULT_DATASET).repo):
    os.makedirs(out_dir, exist_ok=True)
    per_scene.to_csv(os.path.join(out_dir, f'{name}_scenes.csv'), index=False)
    summary.to_csv(os.path.join(out_dir, f'{name}_summary.csv'), index=False)
    with open(os.path.join(out_dir, f'{name}_run.json'), 'w') as f:
        json.dump(run_record(name, per_scene['scene'], with_polygons, dataset), f, indent=1)
