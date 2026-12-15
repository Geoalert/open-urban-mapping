"""What the example adapters share: fetching weights, the ONNX session, the window sweep,
splitting touching roofs and tracing polygons.

An adapter turns a network into the callable ``roofbench.evaluate`` wants,
``model(image, scene) -> (instances, polygons)``. :class:`TiledRoofModel` does every step
but the network itself: subclass it, implement :meth:`TiledRoofModel.tile` to return two score
maps per tile (roof, roof boundary), set the two thresholds, and the rest is done:

1. ``roofbench.tiling.predict_tiled`` runs :meth:`tile` over the scene in the 1024 px tiles
   (32 px margin) that every reference result used;
2. the roof map is thresholded;
3. touching roofs are separated: seeds are the roof minus the boundary, and a watershed grows
   them back over the whole roof, so every rooftop pixel ends up in a roof;
4. each roof of 100 px or more is traced and simplified into a polygon (optional; it adds the
   vector metrics and PRS).
"""
import os
import shutil
import tempfile
import urllib.request

import numpy as np
from scipy import ndimage as ndi

from roofbench.tiling import predict_tiled

MIN_SEED_PX = 64            # seeds smaller than this are noise, not roofs of their own
SIMPLIFY_M = 0.5            # polygon simplification tolerance, ground metres
MIN_POLYGON_PX = 100        # roofs smaller than this get no polygon (the object metric's cut)
CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'roofbench')


def fetch(repo, filename, cache_dir=None):
    """``filename`` of the Hugging Face model *repo*: from the cache, or downloaded into it."""
    path = os.path.join(cache_dir or CACHE_DIR, repo.replace('/', '--'), *filename.split('/'))
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f'https://huggingface.co/{repo}/resolve/main/{filename}'
    print(f'downloading {url} ...', flush=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix='.part')
    os.close(fd)
    try:
        with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 22)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def load_onnx(path, device='auto'):
    """An ONNX Runtime session on the graph at *path*, with every fp16 part run in fp32.

    Graphs exported under fp16 autocast can compute attention scores in fp16, which overflow
    to inf and give all-NaN output on CUDA (the HOT graphs do). The upcast moves healthy
    logits by ~1e-2. *device* is ``'auto'`` (CUDA when ONNX Runtime can load it), ``'cuda'``
    or ``'cpu'``. ``onnxruntime-gpu`` needs the CUDA and cuDNN libraries it was built for;
    an installed PyTorch of the same CUDA major version provides them.
    """
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, numpy_helper

    def fp32(t):
        return numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name)

    graph = onnx.load(path)
    for node in graph.graph.node:
        for a in node.attribute:
            if node.op_type == 'Cast' and a.name == 'to' and a.i == TensorProto.FLOAT16:
                a.i = TensorProto.FLOAT
            elif a.type == onnx.AttributeProto.TENSOR and a.t.data_type == TensorProto.FLOAT16:
                a.t.CopyFrom(fp32(a.t))
    for t in graph.graph.initializer:
        if t.data_type == TensorProto.FLOAT16:
            t.CopyFrom(fp32(t))
    del graph.graph.value_info[:]
    for o in graph.graph.output:
        o.type.tensor_type.elem_type = TensorProto.FLOAT

    providers = ['CPUExecutionProvider']
    if device != 'cpu' and 'CUDAExecutionProvider' in ort.get_available_providers():
        try:
            import torch  # noqa: F401  (its CUDA libraries, if present, serve onnxruntime too)
        except ImportError:
            pass
        if hasattr(ort, 'preload_dlls'):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(graph.SerializeToString(), providers=providers)
    if device == 'cuda' and 'CUDAExecutionProvider' not in session.get_providers():
        raise RuntimeError('onnxruntime could not start on CUDA; see its GPU requirements')
    return session


def window_starts(size, window, stride):
    """Window origins covering ``0..size``, the last one flush with the end."""
    if size < window:
        raise ValueError(f'{size} px is smaller than the {window} px window')
    starts = list(range(0, size - window + 1, stride))
    return starts if starts[-1] == size - window else starts + [size - window]


def sweep(batch, run, mean, std, bands, window, stride, graph_batch=1):
    """A fixed-size network over each tile of *batch* ``(B, 3, h, w)``: windows of *window* px
    at *stride*, overlapping outputs averaged.

    Pixels are normalised as ``(x - mean) / std`` (per band, on the 0..255 scale). *run* maps
    ``(graph_batch, 3, window, window)`` float32 to ``(graph_batch, K, window, window)``; a
    last, short chunk is zero-padded. Returns the output *bands*, ``(B, len(bands), h, w)``.
    """
    b, _, h, w = batch.shape
    mean = np.asarray(mean, np.float32)[:, None, None]
    std = np.asarray(std, np.float32)[:, None, None]
    x = (batch.astype(np.float32) - mean) / std
    crops = [(i, y, z) for y in window_starts(h, window, stride)
             for z in window_starts(w, window, stride) for i in range(b)]
    acc = np.zeros((b, len(bands), h, w), np.float32)
    hits = np.zeros((h, w), np.float32)
    for k in range(0, len(crops), graph_batch):
        chunk = crops[k:k + graph_batch]
        inp = np.zeros((graph_batch, 3, window, window), np.float32)
        for j, (i, y, z) in enumerate(chunk):
            inp[j] = x[i, :, y:y + window, z:z + window]
        out = np.asarray(run(inp))
        for j, (i, y, z) in enumerate(chunk):
            acc[i, :, y:y + window, z:z + window] += out[j, list(bands)]
            if i == 0:
                hits[y:y + window, z:z + window] += 1
    return acc / hits


def roof_instances(roof, boundary, min_seed_px=MIN_SEED_PX):
    """Roof ids ``(H, W)`` from a roof mask and a boundary mask (both boolean).

    Seeds are the roof minus the boundary; a watershed over the roof grows them until they
    meet, so touching roofs come apart without losing a pixel. A piece of the roof that holds
    no seed (a roof that is all boundary) becomes a roof of its own.
    """
    from skimage.segmentation import watershed
    roof = np.asarray(roof, bool)
    seeds, _ = ndi.label(roof & ~np.asarray(boundary, bool))
    if seeds.any():
        sizes = np.bincount(seeds.ravel())
        seeds[sizes[seeds] < min_seed_px] = 0
    labels = watershed(~roof, seeds, mask=roof)
    rest, _ = ndi.label(roof & (labels == 0))
    return np.where(rest > 0, rest + labels.max(), labels).astype(np.int32)


def roof_polygons(instances, gsd_m, simplify_m=SIMPLIFY_M, min_px=MIN_POLYGON_PX):
    """One polygon per roof, in pixel coordinates (roofbench places them on the scene's grid).

    Each roof is traced along its pixel edges and simplified at *simplify_m* ground metres;
    a roof that comes out in several pieces keeps them all as separate rows. Roofs under
    *min_px* pixels are left out, as the object metric leaves them out of the raster.
    """
    import geopandas as gpd
    from rasterio import features
    from shapely.geometry import shape

    tol = simplify_m / gsd_m
    sizes = np.bincount(instances.ravel())
    keep = (instances > 0) & (sizes[instances] >= min_px)
    geoms, ids = [], []
    for geom, value in features.shapes(instances, mask=keep, connectivity=4):
        poly = shape(geom).simplify(tol, preserve_topology=True)
        if not poly.is_empty:
            geoms.append(poly)
            ids.append(int(value))
    return gpd.GeoDataFrame({'roof': ids}, geometry=geoms)


class TiledRoofModel:
    """Base of the example adapters; see the module docstring.

    Subclasses implement :meth:`tile` and set :attr:`roof_threshold` and
    :attr:`boundary_threshold` (a score above it counts). ``polygons=False`` scores the
    raster alone.
    """
    roof_threshold = 0.0
    boundary_threshold = 0.0
    batch_size = 1          # tiles per call of :meth:`tile`

    def __init__(self, polygons=True, simplify_m=SIMPLIFY_M):
        self.polygons = polygons
        self.simplify_m = simplify_m

    def tile(self, batch):
        """``(B, 3, 1024, 1024)`` uint8 -> ``(B, 2, 1024, 1024)``: roof and boundary scores."""
        raise NotImplementedError

    def __call__(self, image, scene):
        scores = predict_tiled(image, self.tile, batch_size=self.batch_size)
        instances = roof_instances(scores[0] > self.roof_threshold,
                                   scores[1] > self.boundary_threshold)
        if not self.polygons:
            return instances
        return instances, roof_polygons(instances, scene.gsd_m, self.simplify_m)
