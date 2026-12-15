"""roofbench — score any rooftop segmentation model on the Geoalert satellite buildings benchmark.

    from roofbench import evaluate

    def model(image, scene):            # image: (3, H, W) uint8 RGB
        return instances                # (H, W) int, 0 = background, 1..n = one per roof

    per_scene, summary = evaluate(model, 'path/to/Geoalert_satellite_buildings')
"""
__version__ = '1.0.0'

from roofbench.dataset import (DATASETS, HF_REPO, SCENES, Scene, download,  # noqa: E402
                              load_scenes)
from roofbench.evaluate import evaluate  # noqa: E402
from roofbench.scoring import Prediction, score_scene, scores, summarize  # noqa: E402

__all__ = ['DATASETS', 'HF_REPO', 'Prediction', 'SCENES', 'Scene', 'download', 'evaluate',
           'load_scenes', 'score_scene', 'scores', 'summarize', '__version__']
