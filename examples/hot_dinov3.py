"""HOT's DINOv3 building segmenters on the benchmark, through ONNX Runtime.

    pip install onnx onnxruntime            # or onnxruntime-gpu
    roofbench score --model examples.hot_dinov3:HotDinov3 --data-root data/Geoalert_satellite_buildings
    roofbench score --model examples.hot_dinov3:HotDinov3L --data-root data/Geoalert_satellite_buildings

The Humanitarian OpenStreetMap Team's building models used in fAIr: a frozen DINOv3 backbone
with an UperNet decoder, trained on HOT's VHR building data (OpenAerialMap chips at zoom 19).

* :class:`HotDinov3`: ViT-S/16, `hotosm/dinov3s-buildings
  <https://huggingface.co/hotosm/dinov3s-buildings>`_ (CC-BY-4.0), 220 MB.
* :class:`HotDinov3L`: ViT-L/16, ``dinov3l_buildings.onnx`` from `kshitijrajsharma/dinov3-hot-buildings
  <https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings>`_ (see its LICENSE.md;
  the DINOv3 weights carry Meta's DINOv3 license), 1.4 GB.

Each ONNX graph takes one 256 x 256 RGB window and returns three logit maps: building mask,
building boundary and a signed distance. The graph is downloaded on first use into
``~/.cache/roofbench``. Inside each 1024 px tile the model runs the model card's own recipe:
256 px windows at a 192 px stride, overlapping logits averaged. The mask logit is cut at the
card's probability threshold 0.4371, and the boundary head (at 0.5) separates touching roofs.

These settings reproduce the rows ``hot-dinov3s`` and ``hot-dinov3l`` of our internal
results on the benchmark scenes. Anything changed (threshold, windows, tiling) is a different
inference and should be reported as such. The polygon step is ours: the card says only that
the polygons are "vectorised and simplified".
"""
import math

from examples.common import SIMPLIFY_M, TiledRoofModel, fetch, load_onnx, sweep

# From the model card: the training data's RGB statistics (0..1, here x 255), the window
# recipe and the probability threshold.
MEAN = (109.574, 102.051, 87.542)
STD = (52.428, 42.687, 40.775)
WINDOW, STRIDE = 256, 192
MASK_PROB = 0.4371
MASK_LOGIT = math.log(MASK_PROB / (1 - MASK_PROB))      # -0.2530


class HotDinov3(TiledRoofModel):
    """HOT ViT-S. *model_path* skips the download; *device* is ``'auto'``, ``'cuda'`` or
    ``'cpu'``."""
    repo, filename = 'hotosm/dinov3s-buildings', 'model.onnx'
    roof_threshold = MASK_LOGIT
    boundary_threshold = 0.0                             # probability 0.5

    def __init__(self, model_path=None, device='auto', polygons=True, simplify_m=SIMPLIFY_M):
        super().__init__(polygons, simplify_m)
        self.session = load_onnx(model_path or fetch(self.repo, self.filename), device)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.graph_batch = inp.shape[0] if isinstance(inp.shape[0], int) else 8

    def run(self, x):
        return self.session.run(None, {self.input_name: x})[0]

    def tile(self, batch):
        return sweep(batch, self.run, MEAN, STD, bands=(0, 1), window=WINDOW, stride=STRIDE,
                     graph_batch=self.graph_batch)


class HotDinov3L(HotDinov3):
    """HOT ViT-L: the same recipe on the larger backbone."""
    repo, filename = 'kshitijrajsharma/dinov3-hot-buildings', 'dinov3l_buildings.onnx'
