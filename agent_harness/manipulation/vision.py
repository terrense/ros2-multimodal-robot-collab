"""Camera geometry shared by the RGB frontend and Cartesian controller."""

import numpy as np

from . import rig


def ray(u, v):
    return np.asarray(rig.ray(u, v))


def locate(u, v, height):
    return np.asarray(rig.locate(u, v, height))


def project(xyz, size):
    """Project a work-surface point onto the already reoriented square RGB view."""
    d = np.asarray(rig.ROT).T @ (np.asarray(xyz) - rig.CAM)
    if d[2] >= -1e-6:
        return -1, -1
    return tuple(np.rint(size * (0.5 + d[:2] / d[2] / rig.SPAN)).astype(int).tolist())
