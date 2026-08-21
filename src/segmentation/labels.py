"""Conversion between the bundle's multi-label output and BraTS voxel labels.

brats_mri_segmentation predicts 3 independent sigmoid channels (not mutually
exclusive classes), in this order per the bundle's configs/metadata.json
network_data_format.outputs.pred.channel_def:
    0: TC (tumor core)     = necrotic core + enhancing tumor
    1: WT (whole tumor)    = edema + necrotic core + enhancing tumor
    2: ET (enhancing tumor)

BraTS voxel-wise convention: 0=background, 1=necrotic/non-enhancing core,
2=edema, 4=enhancing tumor.
"""

from __future__ import annotations

import numpy as np

TC, WT, ET = 0, 1, 2


def multilabel_to_brats(pred: np.ndarray) -> np.ndarray:
    """pred: (3, *spatial) binary array -> (*spatial) label map with values {0,1,2,4}."""
    tc, wt, et = pred[TC].astype(bool), pred[WT].astype(bool), pred[ET].astype(bool)
    labels = np.zeros(wt.shape, dtype=np.uint8)
    labels[wt & ~tc] = 2  # edema: in whole tumor but not tumor core
    labels[tc & ~et] = 1  # necrotic/non-enhancing core: in tumor core but not enhancing
    labels[et] = 4  # enhancing tumor
    return labels
