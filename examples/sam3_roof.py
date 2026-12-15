"""SAM 3 on the benchmark, two ways: asked for "roof" by text, and clicked once on every roof.

    pip install torch pillow huggingface_hub   # and SAM 3: https://github.com/facebookresearch/sam3
    huggingface-cli login                       # facebook/sam3 is gated: accept its license first
    roofbench score --model examples.sam3_roof:Sam3Roof --data-root data/Geoalert_satellite_buildings
    roofbench score --model examples.sam3_roof:Sam3Clicks --data-root data/Geoalert_satellite_buildings

**Sam3Roof** is an automatic model, scored like any other:
SAM 3 detects instances of a text prompt. Each 1024 px tile of the standard tiling is
prompted once with "roof" (which beat "building" and "rooftop" in our trials), and detections
scoring at least 0.3 are kept. They are painted back into the two maps every example adapter
produces: the roof score is the best score of any instance covering a pixel, and the boundary
marks each instance's outline, so instances that touch stay apart in the split.

This reproduces the row ``sam3-roof`` of our internal results.

**Sam3Clicks is not an automatic model: it reads the ground truth.** It gives SAM 3 one
positive click inside every ground-truth roof (the point deepest inside it, farthest from its
edge) and keeps the mask SAM 3 returns for it. Detection is perfect by construction, so its
scores measure how well SAM 3 outlines a roof it has been shown, an upper bound for
click-to-segment mapping. Report them as such, never next to automatic models as if they
were one of them.

The checkpoint (``sam3.pt``, 3.4 GB) comes from the Hugging Face cache, downloaded there on
first use. SAM 3 runs under fp16 autocast on CUDA; a GPU is all but required.
"""
import numpy as np

from examples.common import SIMPLIFY_M, TiledRoofModel

REPO, CHECKPOINT = 'facebook/sam3', 'sam3.pt'
PROMPT = 'roof'
MIN_SCORE = 0.3


def sam3_checkpoint():
    """``sam3.pt`` from the Hugging Face cache, fetched into it if it is not there yet."""
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(REPO, CHECKPOINT)
    except Exception:
        # offline, or no token for the gated repo: a cached copy still serves
        return hf_hub_download(REPO, CHECKPOINT, local_files_only=True)


def paint_instances(masks, scores):
    """``(N, H, W)`` instance masks and their scores -> ``(2, H, W)``: the best score covering
    each pixel, and every instance's outline (its pixels with a neighbour outside it)."""
    import torch
    h, w = masks.shape[1:]
    out = torch.zeros((2, h, w), dtype=torch.float32, device=masks.device)
    if not len(masks):
        return out
    out[0] = (masks * scores[:, None, None]).amax(0)
    outside = torch.nn.functional.max_pool2d((~masks).float()[:, None], 3, 1, 1)[:, 0] > 0
    out[1] = (masks & outside).any(0).float()
    return out


def build_sam3(checkpoint=None, device=None, interactive=False):
    """The SAM 3 image model (with its point-prompt head when *interactive*) and its device."""
    import torch
    from sam3.model_builder import build_sam3_image_model
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_sam3_image_model(checkpoint_path=checkpoint or sam3_checkpoint(),
                                   load_from_HF=False, device=device,
                                   enable_inst_interactivity=interactive)
    return model, device


class Sam3Roof(TiledRoofModel):
    """SAM 3 with the "roof" prompt. *checkpoint* skips the Hugging Face lookup."""
    roof_threshold = MIN_SCORE
    boundary_threshold = 0.5

    def __init__(self, checkpoint=None, device=None, prompt=PROMPT, min_score=MIN_SCORE,
                 polygons=True, simplify_m=SIMPLIFY_M):
        super().__init__(polygons, simplify_m)
        from sam3.model.sam3_image_processor import Sam3Processor
        model, self.device = build_sam3(checkpoint, device)
        self.processor = Sam3Processor(model, device=self.device,
                                       confidence_threshold=float(min_score))
        self.prompt = prompt
        self.roof_threshold = float(min_score)

    def tile(self, batch):
        import torch
        from PIL import Image
        out = []
        with torch.inference_mode():
            for tile in batch:
                with torch.autocast('cuda', dtype=torch.float16,
                                    enabled=self.device.startswith('cuda')):
                    # the processor reads a numpy array's size as channels-first: give it PIL
                    state = self.processor.set_image(Image.fromarray(np.moveaxis(tile[:3], 0, -1)))
                    state = self.processor.set_text_prompt(self.prompt, state)
                masks = state['masks'][:, 0].bool()
                out.append(paint_instances(masks, state['scores'].float().to(masks.device)).cpu().numpy())
        return np.stack(out)


def click_points(instances):
    """One click per roof of *instances*: its pixel farthest from the roof's edge, as
    ``(ids, rows, cols)``. A centroid can fall outside an L-shaped or courtyard roof; this
    point never does."""
    from scipy import ndimage as ndi
    ids = np.unique(instances)
    ids = ids[ids > 0]
    if not len(ids):
        return ids, np.zeros(0, int), np.zeros(0, int)
    # distance to the nearest pixel of another roof or background, per roof
    edge = np.zeros_like(instances, bool)
    edge[:-1] |= instances[:-1] != instances[1:]
    edge[1:] |= instances[1:] != instances[:-1]
    edge[:, :-1] |= instances[:, :-1] != instances[:, 1:]
    edge[:, 1:] |= instances[:, 1:] != instances[:, :-1]
    depth = ndi.distance_transform_edt((instances > 0) & ~edge)
    at = np.array(ndi.maximum_position(depth + (instances > 0), instances, ids))
    return ids, at[:, 0], at[:, 1]


def clicked_part(mask, at):
    """The connected part of *mask* under the click *at* (row, col), or its largest part if
    the click fell outside it: one click asks for one roof, not for every blob SAM adds."""
    from scipy import ndimage as ndi
    parts, n = ndi.label(mask)
    if n <= 1:
        return mask
    keep = parts[at]
    if not keep:
        keep = np.bincount(parts.ravel())[1:].argmax() + 1
    return parts == keep


def largest_parts(instances):
    """Each roof of *instances* reduced to its largest connected part. Where a higher-scoring
    mask overlaps a roof's, it can cut that roof in pieces."""
    from scipy import ndimage as ndi
    out = np.zeros_like(instances)
    for roof, box in enumerate(ndi.find_objects(instances), 1):
        if box is None:
            continue
        own = instances[box] == roof
        parts, n = ndi.label(own)
        if n > 1:
            own = parts == np.bincount(parts.ravel())[1:].argmax() + 1
        out[box][own] = roof
    return out


class Sam3Clicks:
    """SAM 3 clicked once on every ground-truth roof; see the module docstring.

    A roof is prompted on the 1024 px window that has its click in the central 512 px, so a
    roof is cut by the window edge only if it reaches more than 256 px from its click.
    Windows without a click are skipped. Each click keeps the best of SAM 3's three candidate
    masks, and only the part of it under the click; where masks overlap, the higher-scoring
    one takes the pixel, and a roof cut in pieces that way keeps its largest piece.
    """
    WINDOW, CORE = 1024, 512
    CHUNK = 16              # clicks per decoder call

    def __init__(self, checkpoint=None, device=None, polygons=True, simplify_m=SIMPLIFY_M):
        from sam3.model.sam3_image_processor import Sam3Processor
        self.model, self.device = build_sam3(checkpoint, device, interactive=True)
        self.processor = Sam3Processor(self.model, device=self.device)
        self.polygons = polygons
        self.simplify_m = simplify_m

    def masks(self, tile, points):
        """``(n, 2)`` (col, row) clicks on a ``(3, W, W)`` tile -> best masks ``(n, W, W)`` and
        their scores."""
        import torch
        from PIL import Image
        with torch.inference_mode(), torch.autocast(
                'cuda', dtype=torch.float16, enabled=self.device.startswith('cuda')):
            state = self.processor.set_image(Image.fromarray(np.moveaxis(tile, 0, -1)))
            out_m, out_s = [], []
            for k in range(0, len(points), self.CHUNK):
                pts = points[k:k + self.CHUNK].astype(np.float32)
                m, s, _ = self.model.predict_inst(state, point_coords=pts[:, None, :],
                                                  point_labels=np.ones((len(pts), 1), np.int32),
                                                  multimask_output=True)
                m, s = m.reshape(len(pts), -1, *m.shape[-2:]), s.reshape(len(pts), -1)
                best = s.argmax(1)
                out_m.append(m[np.arange(len(pts)), best] > 0)
                out_s.append(s[np.arange(len(pts)), best])
        return np.concatenate(out_m), np.concatenate(out_s)

    def __call__(self, image, scene):
        from examples.common import roof_polygons
        ids, rows, cols = click_points(scene.gt_instances())
        _, h, w = image.shape
        win, core = self.WINDOW, self.CORE
        pad = (win - core) // 2
        padded = np.zeros((3, h + win, w + win), image.dtype)
        padded[:, pad:pad + h, pad:pad + w] = image
        instances = np.zeros((h, w), np.int32)
        best = np.full((h, w), -np.inf, np.float32)
        ky, kx = rows // core, cols // core
        for ty, tx in sorted(set(zip(ky.tolist(), kx.tolist()))):
            sel = (ky == ty) & (kx == tx)
            y0, x0 = ty * core - pad, tx * core - pad          # window origin on the scene
            tile = padded[:, y0 + pad:y0 + pad + win, x0 + pad:x0 + pad + win]
            masks, scores = self.masks(tile, np.stack([cols[sel] - x0, rows[sel] - y0], 1))
            ys, xs = slice(max(y0, 0), min(y0 + win, h)), slice(max(x0, 0), min(x0 + win, w))
            crop = (slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0))
            clicks = zip(rows[sel] - y0, cols[sel] - x0)
            for roof, mask, score, at in zip(ids[sel], masks, scores, clicks):
                take = clicked_part(mask, at)[crop] & (score > best[ys, xs])
                instances[ys, xs][take] = roof
                best[ys, xs][take] = score
        instances = largest_parts(instances)
        if not self.polygons:
            return instances
        return instances, roof_polygons(instances, scene.gsd_m, self.simplify_m)
