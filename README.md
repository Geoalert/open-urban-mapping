# Open Urban Mapping benchmark

> **This repository is now a benchmark.** It used to hold the Open Urban Mapping datasets:
> building footprints, vegetation and population layers. They are still on the
> [`legacy` branch](../../tree/legacy), under the same Open Database License (ODbL).

**Score building models on the outlines they draw, not only on the pixels they cover.**

Pixel IoU tells you how much of a roof a model covered. It does not tell you whether the
outline can go on a map. In the [example below](#polygon-regularity-score-prs), three models
outline the same roof at IoU 0.95–0.98. One draws the 8 real corners and nothing else.
Another adds 7 extra ones, and the third rounds a corner off and steps along a wall.

This repository holds `roofbench`, the scoring suite we use for Geoalert's own building
models, and its results on two benchmarks:

* [**Satellite Buildings**](https://huggingface.co/datasets/Geoalert/Geoalert_satellite_buildings)
  (the default): 17 very-high-resolution satellite scenes from 13 cities on 4 continents,
  with ~15,900 hand-drawn roof polygons;
* [**Aerial Buildings**](https://huggingface.co/datasets/Geoalert/Geoalert_aerial_buildings)
  (`--dataset aerial`): 12 aerial regions at 0.09–0.15 m in 8 countries on 5 continents,
  with ~11,200 roof polygons.

Besides pixel and object scores, it measures what IoU misses:

* **boundary IoU**: IoU in a 1 m band along the true roof edge, so the easy interior drops out;
* **outline within 1 m**: the share of matched roofs whose whole outline stays within 1 m
  of the ground truth;
* **Polygon Regularity Score (PRS)**: how well the corners of the delivered polygons match
  the real ones, within 1 m. Staircases and missing corners both cost;
* **corner angle error** and **vertices per corner**: whether a 90° corner is drawn at 90°,
  and how noisy the outline is.

## What IoU hides

On the aerial benchmark, pixel IoU puts our aerial model (0.854), HOT DINOv3 ViT-L (0.812)
and SAM 3 with the text prompt "roof" (0.806) within 5 points of each other. Outlines tell
them apart: 65% of matched roofs stay within 1 m for our model, 47% and 44% for the other
two. On satellite imagery the gap is wider: 27% against 5% and 4%, and PRS 0.26 against
0.07 and 0.09. Full tables are [below](#results).

We built these benchmarks and we also make the mapflow-buildings models, so read our rows
with that in mind. Every model's polygons and the adapters that reproduce the open models
are in this repository: you can check the numbers, or open the polygons over the imagery.

## Score your own model

You plug in your model as a Python function. roofbench runs it on every scene and reports
the scores above, computed exactly as we compute them for our own models.

* **Self-contained.** The suite needs only the dataset (`rgb.tif` + `rt.geojson` per scene).
  It builds the scoring grid, the rooftop masks and the roof instances itself.
* **No deep-learning dependencies.** numpy, scipy, pandas, rasterio, shapely, geopandas
  and scikit-image. Bring your own framework.

## Results

Scores are pooled over the scenes of a benchmark (see [Metrics](#metrics)).

### Satellite benchmark, 17 scenes

| model | pixel IoU | boundary IoU | object F1 | outline ≤ 1 m | vector F1 | PRS | corner angle error | vertices per corner |
|---|---|---|---|---|---|---|---|---|
| **mapflow-buildings** (Geoalert) | **0.802** | **0.440** | **0.688** | **0.265** | **0.686** | **0.263** | **9.0°** | **0.97** |
| SAM 3, text prompt "roof" | 0.607 | 0.396 | 0.504 | 0.036 | 0.505 | 0.089 | 39.4° | 2.31 |
| HOT DINOv3 ViT-L + UperNet | 0.612 | 0.411 | 0.410 | 0.047 | 0.413 | 0.072 | 39.7° | 2.91 |
| HOT DINOv3 ViT-S + UperNet | 0.537 | 0.376 | 0.336 | 0.042 | 0.338 | 0.074 | 37.9° | 3.04 |
| *SAM 3, one click per ground-truth roof* ¹ | *0.638* | *0.461* | *0.649* | *0.035* | *0.653* | *0.071* | *42.4°* | *3.09* |

### Aerial benchmark, 12 regions, scored at 0.15 m

| model | pixel IoU | boundary IoU | object F1 | outline ≤ 1 m | vector F1 | PRS | corner angle error | vertices per corner |
|---|---|---|---|---|---|---|---|---|
| **mapflow-buildings-aerial** (Geoalert) | **0.854** | **0.641** | **0.756** | **0.653** | **0.766** | **0.497** | **15.4°** | **1.06** |
| SAM 3, text prompt "roof" | 0.806 | 0.598 | 0.669 | 0.441 | 0.674 | 0.338 | 23.2° | 1.24 |
| HOT DINOv3 ViT-L + UperNet | 0.812 | 0.604 | 0.644 | 0.465 | 0.647 | 0.322 | 21.1° | 1.52 |
| HOT DINOv3 ViT-S + UperNet | 0.673 | 0.520 | 0.570 | 0.396 | 0.570 | 0.303 | 20.9° | 1.62 |
| *SAM 3, one click per ground-truth roof* ¹ | *0.782* | *0.567* | *0.885* | *0.346* | *0.893* | *0.300* | *24.5°* | *1.39* |

**These scores are on a 0.15 ± 0.05 m grid**, close to the native resolution of the imagery,
not on the 0.30 m grid `roofbench score --dataset aerial` uses, so the two do not compare.
To score a model the way this table was made:

```python
import os
from roofbench import DATASETS, Scene, evaluate

root = 'data/Geoalert_aerial_buildings'
regions = [Scene(r, os.path.join(root, r), target_gsd=0.15, gsd_tolerance=0.05)
           for r in DATASETS['aerial'].scenes]
per_scene, summary = evaluate(model, regions)
```

The HOT models were trained on imagery of about 0.3 m, so 0.15 m is outside what they were
made for.

¹ **Not an automatic model:** it is given a point inside every ground-truth roof, so it
cannot miss one. It shows how well SAM 3 outlines a roof once it has been shown where it is,
an upper bound for click-to-segment mapping. Its object scores say little for that reason;
its outlines and corners are no better than with the text prompt.

The open models are reproduced by the adapters in [`examples/`](#examples-open-models).
mapflow-buildings is Geoalert's production rooftop model and mapflow-buildings-aerial its
model for aerial imagery; their weights are not public.

The polygons every model delivered are in [`predictions/`](predictions) (satellite) and
[`predictions/aerial/`](predictions/aerial), one GeoJSON per scene (WGS 84), next to its
per-scene and pooled scores: compare them with your own, or open them over the imagery.

## Install

```bash
pip install .                 # or: pip install -e .[test]
```

Python ≥ 3.9.

## Get the data

```bash
roofbench download --to data/Geoalert_satellite_buildings                  # ~1.3 GB
roofbench download --to data/Geoalert_aerial_buildings --dataset aerial    # ~1.7 GB
```

`download` needs nothing beyond the standard library and skips files already there
(`--force` fetches them again). A copy you already have (for example from
`huggingface_hub.snapshot_download`) works too.

A dataset that is private or gated on Hugging Face needs an account with access to it:
`download` sends the token in `HF_TOKEN`, or the login `huggingface-cli login` stored.

## Plug in a model

A model is any callable that takes one **whole scene** and returns rooftop instances on the
same grid:

```python
def model(image, scene):
    """image: (3, H, W) uint8 RGB. scene: roofbench.Scene (this argument is optional)."""
    ...
    return instances        # (H, W) int: 0 = background, 1..n = one id per roof
```

* `instances` must be an `(H, W)` integer array with a distinct positive id per roof. A
  boolean (or 0/1) mask is accepted too; its 4-connected components are then the roofs.
* **Give every rooftop pixel to a roof.** Where two roofs touch, let their ids meet; do not
  carve a background gap between them. The pixel scores read `instances > 0`.
* Pixels where all three bands are 0 are **nodata**. They are scored on neither side, so
  whatever you predict there does not count.
* The `scene` argument carries what georeferenced output needs: `scene.transform`,
  `scene.crs` and `scene.gsd_m` (metres per pixel).

To also score the **polygons** your pipeline delivers (the vector and regularization
metrics), return them alongside the instances:

```python
    return instances, polygons      # geopandas.GeoDataFrame, one row per roof
```

A `GeoDataFrame` with a CRS is reprojected as needed. Without a CRS its coordinates are
read as pixel `(col, row)` on the scene's grid. Return polygons for every scene or for none.

### Tiled models

Most networks take fixed-size tiles. `roofbench.tiling.predict_tiled` runs one over a whole
scene the way our reference results were produced: 1024 px windows with a 32 px margin,
zero padding outside the image.

```python
import numpy as np
from scipy import ndimage as ndi
from roofbench.tiling import predict_tiled

def model(image, scene):
    probs = predict_tiled(image, my_network_on_a_batch)   # (B,3,1024,1024) -> (B,1,1024,1024)
    roofs = probs[0] > 0.5
    return ndi.label(roofs)[0]          # or your own instance split
```

### Examples: open models

`examples/` wraps three open models, scored exactly as we score them internally:

| adapter | model | weights | needs |
|---|---|---|---|
| `examples.hot_dinov3:HotDinov3` | HOT DINOv3 ViT-S + UperNet | [`hotosm/dinov3s-buildings`](https://huggingface.co/hotosm/dinov3s-buildings), 220 MB, CC-BY-4.0 | `onnx`, `onnxruntime` |
| `examples.hot_dinov3:HotDinov3L` | HOT DINOv3 ViT-L + UperNet | [`kshitijrajsharma/dinov3-hot-buildings`](https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings), 1.4 GB | `onnx`, `onnxruntime` |
| `examples.sam3_roof:Sam3Roof` | SAM 3, text prompt "roof" | [`facebook/sam3`](https://huggingface.co/facebook/sam3), 3.4 GB, gated | `torch`, [`sam3`](https://github.com/facebookresearch/sam3), `huggingface_hub` |

```bash
pip install onnx onnxruntime            # onnxruntime-gpu for CUDA
roofbench score --model examples.hot_dinov3:HotDinov3 --data-root data/Geoalert_satellite_buildings
```

Weights are downloaded on first use (into `~/.cache/roofbench`, or the Hugging Face cache for
SAM 3). Each adapter runs its model card's own recipe inside the standard tiling. It then
separates touching roofs with the model's boundary output and traces polygons.

`examples.sam3_roof:Sam3Clicks` is a different kind of example: it **reads the ground truth**.
It clicks SAM 3 once inside every ground-truth roof and keeps the mask it returns, so
detection is perfect by construction. Its scores say how well SAM 3 outlines a roof it has
been shown, an upper bound for click-to-segment mapping. Never put them in a table of
automatic models.

To wrap a model of your own, subclass `examples.common.TiledRoofModel`. Implement `tile()`
to return a roof score and a boundary score per pixel of a 1024 px tile, and set the two
thresholds. Tiling, the instance split and the polygons come with it.

### Run it

```python
from roofbench import evaluate

per_scene, summary = evaluate(model, 'data/Geoalert_satellite_buildings',
                              out_dir='results', name='my-model')
print(summary[['group', 'pixel_IoU', 'object_F1', 'PRS']])
```

or from the command line, with the model given as `package.module:attribute` (a class is
instantiated with no arguments):

```bash
roofbench score --model my_package.models:RoofModel --data-root data/Geoalert_satellite_buildings
roofbench score --model examples.oracle:oracle --data-root data/Geoalert_satellite_buildings
roofbench score --model examples.hot_dinov3:HotDinov3 --data-root data/Geoalert_satellite_buildings
roofbench score --model my_package.models:RoofModel --dataset aerial --data-root data/Geoalert_aerial_buildings
```

`--dataset aerial` (`dataset='aerial'` in Python) scores the aerial benchmark; the default is
the satellite one. The second command scores the ground truth against itself: every score should be 1.0, except
`object_F1` below it (predicted roofs under 100 px are dropped, see below: a hair on the
satellite set, more on the aerial one, whose sheds are small). It is a quick check of an
installation.

Each run writes three files:

* `{name}_scenes.csv`: counters and scores per scene;
* `{name}_summary.csv`: scores pooled over all scenes (`ALL`), plus one row per group with
  `--group-by continent` (or `country`, `setting`; `city` on satellite, `location` on aerial);
* `{name}_run.json`: the package version, the dataset, the scenes and the protocol. Two results compare
  only when these agree.

`--save-polygons DIR` (`polygons_dir=` in Python) also writes the model's polygons there,
one `{scene}.geojson` per scene in WGS 84, as in [`predictions/`](predictions).

`--scenes` restricts a run to some scenes. A restricted run is not a benchmark result.

## How a scene is scored

**Grid.** A scene is scored at its native resolution when its ground sample distance lies
within 0.30 ± 0.12 m (measured geodesically at the image centre). Otherwise the image is
resampled to 0.30 m with a Lanczos filter. Your model receives the image on this grid.
The protocol is the same for both benchmarks, so the aerial regions (0.09–0.15 m) are
resampled to 0.30 m: the aerial benchmark measures roofs in sharper, nadir imagery, not
at a finer resolution. The [results table](#aerial-benchmark-12-regions-scored-at-015-m) above
is the exception: it was scored at 0.15 m.

**Ground truth.** `rt.geojson` is taken to its UTM zone, made valid, split into single
polygons (empty geometries dropped) and simplified at 5 cm. The polygons are rasterized
(pixel centres) into the rooftop mask. To separate roofs that share a wall, every polygon's
outline is buffered 0.3 m each side and a watershed regrows the roofs from what lies off
the outlines, leaving a one-pixel line between neighbours. Nodata is cut from the ground
truth before anything is scored.

**Pooling.** Every metric is accumulated as counters and pooled over scenes: `ALL` is the
score of all scenes taken as one, not an average of per-scene scores. A large dense scene
therefore weighs more than a small sparse one, in proportion to what it contains.

## Metrics

All tolerances are in ground metres, so they mean the same at 0.25 and at 0.4 m/px.

| column | what it measures |
|---|---|
| `pixel_IoU`, `pixel_precision`, `pixel_recall` | rooftop pixels |
| `boundary_IoU` (+ precision / recall) | the same, restricted to a 1 m band straddling the ground-truth roof edge. The easy interior drops out, so the score is decided by where the edge was put. |
| `object_F1` (+ precision / recall) | roofs matched one-to-one at IoU > 0.5. Predicted roofs under 100 px are dropped first. |
| `outline_acc_1m` | of the matched roofs, the share whose outline stays within 1 m of the ground truth all the way round (two-way Hausdorff). A cut-off wing or a spur fails it even at high IoU. |
| `outline_ext_acc_1m` | the same, with instance separation taken out: edges of the merged masks, scored per ground-truth roof that the prediction covers by more than 50%. The gap to `outline_acc_1m` is what separation costs. |
| `vector_F1` (+ precision / recall), `vector_IoU` | *with polygons*: polygons matched at IoU > 0.5, and the area IoU of everything drawn against everything marked |
| `PRS` | *with polygons*: the **Polygon Regularity Score**, below |

### Polygon Regularity Score (PRS)

How well the corners of the delivered polygons reproduce the corners of the hand-drawn
outlines. A mask can reach 0.95 IoU and still turn into a 60-vertex staircase, and a tidy
rectangle can have its corners half a metre off. IoU sees neither; PRS sees both.

1. Polygons are paired with ground-truth polygons at IoU > 0.5. Only paired buildings are
   scored; `prs_coverage` says how many that is.
2. A **corner** is a vertex where the outline turns by at least 10°, on both sides. Extra
   clicks along a straight wall are not corners; every step of a pixel staircase is.
3. Corners are matched one-to-one within 1 m, inside each building pair.
4. A matched corner at distance *d* earns `1 − d / 1 m`; an unmatched corner on either side
   earns nothing.

```
PRS = 2 · Σ credit / (ground-truth corners + predicted corners)
```

PRS is a **soft corner F1**. With full credit for every match it would be the corner F1 at
1 m. With the linear credit it equals that F1 averaged over every tolerance from 0 to 1 m
(for the same matching), the way COCO AP averages over IoU thresholds. Missing corners
(over-simplification) and extra ones (staircase, wobble) cost the same.

![PRS on two buildings: mapflow-buildings draws the real corners; SAM 3 and HOT ViT-L reach
similar IoU with wobbly, many-vertex outlines](docs/prs_example.png)

Two buildings from the benchmark, as three models delivered them (Huston_3 and Mytishi_1;
the polygons are in [`predictions/`](predictions)):

* **Top: IoU cannot tell these outlines apart, PRS can.** All three cover the roof at IoU
  0.95–0.98. mapflow-buildings draws the 8 real corners and nothing else, each about 0.3 m
  from the hand-drawn one: PRS 0.68. SAM 3 has a point within 1 m of every real corner too,
  but 0.7 m off on average, and it adds 7 more, most where the east wall wobbles: 0.22. HOT ViT-L
  rounds the south-west corner and steps along the south wall: 3 corners matched of 8, 0.17.
* **Bottom: an L-shaped roof.** mapflow-buildings keeps the inner (reflex) corner and the
  right angles: 6 of 6 corners, PRS 0.74. SAM 3 and HOT ViT-L trace the eaves with 19 and 21
  vertices and cut the inner corner off; 2 and 3 of the 6 real corners are matched, PRS
  0.08 and 0.09.

| readout | meaning |
|---|---|
| `prs_precision` / `prs_recall` | drawn corners that are real / real corners that are drawn, at 1 m |
| `prs_dist_m` | mean distance of matched corners |
| `prs_angle_err_deg` | mean error of the turn angle at matched corners: a corner in the right place drawn at 80° instead of 90° shows here |
| `prs_vtx_ratio` | predicted ÷ ground-truth corners: 1 is the right complexity, > 1 noisy, < 1 over-simplified |
| `prs_coverage` | paired ÷ ground-truth buildings |

**Report PRS together with `prs_coverage` or `vector_F1`.** PRS is defined on the buildings
a model found, so on its own it would flatter a model that finds only the easy ones.

## Reading the numbers

* Precision, recall, IoU and F1 are 0 when undefined (nothing predicted, nothing to find).
  Outline shares and PRS readouts are empty (NaN) when there is nothing to measure.
* Object matching runs on the instances as given, so two models that split touching roofs
  differently are scored differently on `object_F1` and `outline_acc_1m`.
  `outline_ext_acc_1m` is the edge score that does not depend on it.
* Known label issues are listed on the dataset cards (off-nadir lean in Abu-Dhabi and tall
  districts; empty geometries in Tangshan and Thane, which are dropped).
* Region numbers of the aerial benchmark are names, not counts: read them as strings
  (`pd.read_csv(..., dtype={'scene': str})`).

## Citation

```bibtex
@misc{geoalert_satellite_buildings,
  title        = {Geoalert Satellite Buildings Benchmark},
  author       = {{Geoalert}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/datasets/Geoalert/Geoalert_satellite_buildings}}
}

@misc{geoalert_aerial_buildings,
  title        = {Geoalert Aerial Buildings Benchmark},
  author       = {{Geoalert}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/datasets/Geoalert/Geoalert_aerial_buildings}}
}
```

## Development

```bash
pip install -e .[test]
pytest
```

The tests build small synthetic scenes in a temporary directory; they need no download.

## Licence

The code in this repository is licensed under [Apache-2.0](LICENSE). The model weights the
adapters download and the datasets on Hugging Face carry their own licences.
