"""A "model" that returns the ground truth — a sanity check of an installed suite.

    roofbench score --model examples.oracle:oracle --data-root path/to/Geoalert_satellite_buildings

The stored instances are separated by one-pixel gaps where roofs touch; a model's output
need not be, so the gaps are filled with the nearest roof here. Expect every pixel,
boundary, vector and PRS score at 1.0. Object F1 stays a little under it: predicted
instances under 100 pixels are dropped before matching, and the oracle's small roofs are
no exception.
"""
import numpy as np
from scipy import ndimage as ndi


def oracle(image, scene):
    instances = scene.gt_instances()
    gaps = scene.gt_mask() & image.any(axis=0) & (instances == 0)
    if gaps.any():
        idx = ndi.distance_transform_edt(instances == 0, return_distances=False,
                                         return_indices=True)
        instances = np.where(gaps, instances[idx[0], idx[1]], instances)
    return instances, scene.gt_polygons()
