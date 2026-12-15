"""The example adapters' pieces, with stand-in networks (no downloads, no onnxruntime)."""
import numpy as np
import pytest

from examples import common
from examples import hot_dinov3 as hd
from roofbench import evaluate


def test_window_starts_cover_the_tile_flush():
    assert common.window_starts(1024, 256, 192) == [0, 192, 384, 576, 768]
    assert common.window_starts(300, 256, 192) == [0, 44]
    with pytest.raises(ValueError):
        common.window_starts(200, 256, 192)


def test_sweep_averages_overlaps_back_to_the_input():
    rng = np.random.default_rng(0)
    batch = rng.integers(0, 256, (2, 3, 512, 512), dtype=np.uint8)
    # a "network" that echoes its normalised input: averaging overlaps must give it back
    out = common.sweep(batch, lambda x: x, hd.MEAN, hd.STD, bands=(0, 1, 2), window=256,
                       stride=192, graph_batch=3)
    expected = ((batch.astype(np.float32) - np.array(hd.MEAN, np.float32)[:, None, None])
                / np.array(hd.STD, np.float32)[:, None, None])
    assert out.shape == (2, 3, 512, 512)
    np.testing.assert_allclose(out, expected, atol=1e-5)


def touching_pair():
    roof = np.zeros((60, 60), bool)
    roof[10:50, 10:50] = True                    # one blob ...
    boundary = np.zeros_like(roof)
    boundary[10:50, 29:31] = True                # ... with a predicted wall down the middle
    return roof, boundary


def test_touching_roofs_split_without_losing_pixels():
    roof, boundary = touching_pair()
    inst = common.roof_instances(roof, boundary)
    assert inst.max() == 2
    assert ((inst > 0) == roof).all()
    assert inst[20, 15] != inst[20, 45]


def test_a_roof_without_seed_is_kept():
    roof = np.zeros((40, 40), bool)
    roof[5:10, 5:10] = True                      # 25 px: its seed is below MIN_SEED_PX
    inst = common.roof_instances(roof, np.zeros_like(roof))
    assert inst.max() == 1 and (inst > 0).sum() == 25


def test_polygons_one_per_roof_in_pixel_coordinates():
    inst = common.roof_instances(*touching_pair())
    polys = common.roof_polygons(inst, gsd_m=0.3)
    assert polys.crs is None and sorted(polys['roof']) == [1, 2]
    assert polys.geometry.area.sum() == pytest.approx(40 * 40, rel=0.01)
    assert all(len(g.exterior.coords) == 5 for g in polys.geometry)   # rectangles stay 4 corners


def test_painted_instances_keep_touching_roofs_apart():
    torch = pytest.importorskip('torch')
    from examples.sam3_roof import paint_instances
    masks = torch.zeros((2, 40, 40), dtype=torch.bool)
    masks[0, 5:35, 5:20] = True
    masks[1, 5:35, 20:35] = True                 # shares an edge with the first
    out = paint_instances(masks, torch.tensor([0.9, 0.6])).numpy()
    assert out[0, 10, 10] == pytest.approx(0.9) and out[0, 10, 30] == pytest.approx(0.6)
    inst = common.roof_instances(out[0] > 0.3, out[1] > 0.5)
    assert inst.max() == 2 and inst[20, 10] != inst[20, 30]


def test_adapter_runs_through_evaluate(scenes, monkeypatch):
    """An adapter end to end, its ONNX session replaced by a network that thresholds the
    (random) image: the wiring is under test, not the scores."""
    def fake_run(x):
        bright = x.mean(axis=1, keepdims=True) > 0.5
        return np.concatenate([np.where(bright, 5.0, -5.0), np.full_like(x[:, :1], -5.0),
                               np.zeros_like(x[:, :1])], axis=1)

    model = hd.HotDinov3.__new__(hd.HotDinov3)
    common.TiledRoofModel.__init__(model)
    model.graph_batch = 4
    monkeypatch.setattr(model, 'run', fake_run, raising=False)
    per_scene, summary = evaluate(model, scenes, progress=False)
    assert len(per_scene) == len(scenes)
    for col in ('pixel_IoU', 'object_F1', 'vector_F1', 'PRS'):
        assert col in summary.columns


def test_clicks_keep_one_part_per_roof():
    from examples.sam3_roof import click_points, clicked_part, largest_parts
    inst = np.zeros((40, 60), np.int32)
    inst[5:15, 5:45] = 1
    inst[5:35, 5:15] = 1          # an L: its centroid is outside, its click must not be
    inst[20:30, 40:55] = 2
    ids, rows, cols = click_points(inst)
    assert list(ids) == [1, 2]
    assert all(inst[r, c] == i for i, r, c in zip(ids, rows, cols))
    mask = np.zeros((40, 60), bool)
    mask[0:4, 0:4] = mask[20:30, 40:55] = True        # a stray blob and the clicked roof
    assert clicked_part(mask, (25, 47)).sum() == 150
    cut = np.zeros((10, 10), np.int32)
    cut[:, :3] = 1; cut[:, 4:] = 1; cut[:, 3] = 2     # roof 1 cut in two by roof 2
    out = largest_parts(cut)
    assert (out == 1).sum() == 60 and (out == 2).sum() == 10
