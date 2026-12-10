"""End to end: model callables of every accepted shape, over synthetic scenes."""
import os
import shutil

import geopandas as gpd
import numpy as np
import pytest

from examples.oracle import oracle
from roofbench import Prediction, Scene, evaluate, load_scenes, score_scene
from roofbench.cli import main as cli_main
from roofbench.tiling import predict_tiled

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def test_the_oracle_scores_one(scenes):
    per_scene, summary = evaluate(oracle, scenes, progress=False)
    allrow = summary.iloc[-1]
    assert allrow['group'] == 'ALL' and allrow['scenes'] == 3
    for col in ('pixel_IoU', 'boundary_IoU', 'object_F1', 'outline_acc_1m',
                'outline_ext_acc_1m', 'vector_F1', 'vector_IoU', 'PRS', 'prs_coverage'):
        assert allrow[col] == pytest.approx(1.0), col
    assert allrow['prs_dist_m'] == pytest.approx(0.0, abs=1e-6)
    assert list(per_scene.scene) == ['a', 'b', 'c']


def test_pooled_scores_come_from_summed_counters(scenes):
    def model(image):                      # one argument: the scene is optional
        out = np.zeros(image.shape[1:], np.int64)
        out[60:120, 20:100] = 1
        return out

    per_scene, summary = evaluate(model, scenes, progress=False)
    tp, fp, fn = (per_scene[c].sum() for c in ('pxl_tp', 'pxl_fp', 'pxl_fn'))
    assert summary.iloc[-1]['pixel_IoU'] == pytest.approx(tp / (tp + fp + fn))
    assert 'PRS' not in summary.columns    # no polygons, no vector metrics


def test_a_binary_mask_and_a_label_map_agree_on_separate_roofs(scenes):
    s = scenes[2]                          # two roofs that do not touch
    inst = s.gt_instances()
    assert score_scene(s, Prediction(inst)) == score_scene(s, Prediction(inst > 0))


def test_nodata_is_scored_on_neither_side(scenes):
    s = scenes[1]
    res = score_scene(s, Prediction(np.ones((s.height, s.width), np.int64)))
    assert res['pxl_tp'] + res['pxl_fp'] == int(s.valid().sum())


def test_polygons_in_pixel_coordinates(scenes):
    def model(image, scene):
        gt = scene.gt_polygons().to_crs(scene.crs)
        t = ~scene.transform
        pix = gt.geometry.affine_transform([t.a, t.b, t.d, t.e, t.c, t.f])
        return oracle(image, scene)[0], gpd.GeoDataFrame(geometry=list(pix))   # no CRS

    _, summary = evaluate(model, scenes, progress=False)
    assert summary.iloc[-1]['PRS'] == pytest.approx(1.0)


def test_a_shifted_outline_loses_prs_linearly(scenes):
    def model(image, scene):
        gt = scene.gt_polygons().to_crs(scene.crs)
        return oracle(image, scene)[0], gt.set_geometry(gt.geometry.translate(0.4, 0))

    _, summary = evaluate(model, scenes, progress=False)
    assert summary.iloc[-1]['PRS'] == pytest.approx(0.6, abs=1e-3)


def test_wrong_outputs_are_refused(scenes):
    with pytest.raises(ValueError, match='the scene is'):
        evaluate(lambda img: np.zeros((10, 10), np.int64), scenes, progress=False)
    with pytest.raises(TypeError, match='integer or boolean'):
        evaluate(lambda img: np.zeros(img.shape[1:], np.float32), scenes, progress=False)
    calls = []

    def flaky(image, scene):
        calls.append(scene.name)
        inst = scene.gt_instances()
        return (inst, scene.gt_polygons()) if len(calls) == 1 else inst

    with pytest.raises(ValueError, match='everywhere or nowhere'):
        evaluate(flaky, scenes, progress=False)


def test_load_scenes_refuses_unknown_and_missing(tmp_path):
    with pytest.raises(ValueError, match='unknown scene'):
        load_scenes(str(tmp_path), ['Atlantis'])
    with pytest.raises(FileNotFoundError, match='roofbench download'):
        load_scenes(str(tmp_path), ['Cairo_0'])


def test_cli_scores_and_writes_tables(scenes_dir, tmp_path, monkeypatch):
    # the CLI scores benchmark scenes only, so present synthetic ones under benchmark names
    for name, src in (('Cairo_0', 'a'), ('Miri', 'c')):
        shutil.copytree(os.path.join(scenes_dir, src), tmp_path / 'data' / name)
    monkeypatch.chdir(REPO)
    out = tmp_path / 'res'
    assert cli_main(['score', '--model', 'examples.oracle:oracle', '--data-root',
                     str(tmp_path / 'data'), '--scenes', 'Cairo_0', 'Miri',
                     '--out', str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {'oracle_scenes.csv', 'oracle_summary.csv',
                                               'oracle_run.json'}


def test_tiling_covers_every_pixel_once_from_a_window_centre():
    img = np.arange(3 * 70 * 90, dtype=np.float32).reshape(3, 70, 90)
    seen = []

    def fn(batch):
        seen.append(batch.shape)
        return batch[:, :1] * 2

    out = predict_tiled(img, fn, tile=32, margin=4, batch_size=3)
    np.testing.assert_array_equal(out, img[:1] * 2)
    assert all(s[2:] == (32, 32) for s in seen)


def test_saved_polygons_are_the_scored_ones(scenes, tmp_path):
    _, summary = evaluate(oracle, scenes, polygons_dir=str(tmp_path), progress=False)
    for scene in scenes:
        saved = gpd.read_file(tmp_path / f'{scene.name}.geojson')
        assert saved.crs.to_epsg() == 4326
        assert len(saved) == len(scene.gt_polygons())
    # scored back from the files, they keep the oracle's vector scores (1 cm rounding)
    def from_files(image, scene):
        return scene.gt_instances(), gpd.read_file(tmp_path / f'{scene.name}.geojson')
    _, again = evaluate(from_files, scenes, progress=False)
    assert again.iloc[-1]['vector_F1'] == pytest.approx(summary.iloc[-1]['vector_F1'])
    assert again.iloc[-1]['vector_IoU'] == pytest.approx(1.0, abs=1e-3)
