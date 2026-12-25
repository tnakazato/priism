from __future__ import annotations

import logging
from functools import partial
from collections import namedtuple
from collections.abc import Callable

import numpy as np

logger = logging.getLogger(__name__)

MAXITER = 50000
MINITER = 100
TD = 50
ETA = 1.1


def soft_thresold(v: np.ndarray, eta: float) -> np.ndarray:
    """Apply soft-thresholding to an array.

    Args:
        v: input array
        eta: threshold value
    Returns:
        Soft-thresholded array
    """
    abs_eta = abs(eta)

    return np.sign(v) * np.maximum(np.abs(v) - abs_eta, 0.0)


def soft_thresold_nonneg(v: np.ndarray, eta: float) -> np.ndarray:
    """Apply soft-thresholding to a non-negative array.

    Args:
        v: input array
        eta: threshold value
    Returns:
        Soft-thresholded array
    """
    abs_eta = abs(eta)

    return np.maximum(v - abs_eta, 0.0)


def soft_threshold_box(vec: np.ndarray, eta: float, box_flag: bool, box: np.ndarray | None, threshold_func: Callable[[np.ndarray, float], np.ndarray]) -> np.ndarray:
    """Apply soft-thresholding with box constraints.

    Args:
        vec: input numpy array
        eta: threshold value
        box_flag: if True, apply box constraints
        box: box constraints array (same shape as vec) or None
        threshold_func: vectorized function to apply for thresholding

    Returns:
        Soft-thresholded numpy array
    """
    nvec = threshold_func(vec, eta)

    if box_flag:
        nvec = nvec * box

    return nvec


def TSV(xvec: np.ndarray) -> float:
    """Compute the Total Squared Variation (TSV) of an image.

    Args:
        xvec: 2D numpy array representing the image (length Nx*Ny)

    Returns:
        TSV value as a float
    """
    return np.square(np.diff(xvec, axis=0)).sum() + \
        np.square(np.diff(xvec, axis=1)).sum()


def d_TSV(xvec: np.ndarray) -> np.ndarray:
    """Compute the gradient of the Total Squared Variation (TSV) of an image.

    Args:
        xvec: 2D numpy array representing the image (length Nx*Ny)

    Returns:
        Gradient of TSV as a numpy array of the same shape as xvec
    """
    dtmp = np.zeros(xvec.shape, dtype=float)

    # Vertical differences
    diff_x = np.diff(xvec, axis=0)
    dtmp[:-1, :] -= 2 * diff_x
    dtmp[1:, :] += 2 * diff_x

    # Horizontal differences
    diff_y = np.diff(xvec, axis=1)
    dtmp[:, :-1] -= 2 * diff_y
    dtmp[:, 1:] += 2 * diff_y

    return dtmp


def calc_Q_part(xvec1: np.ndarray, xvec2: np.ndarray, c: float, AyAz: np.ndarray) -> float:
    """Calculate the Q part of the cost function.

    Args:
        xvec1: first image array (length Nx*Ny)
        xvec2: second image array (length Nx*Ny)
        c: current c parameter
        AyAz: auxiliary array (length Nx*Ny)

    Returns:
        Q part value as a float
    """
    # x1 - x2
    buf_vec = xvec1 - xvec2
    # (x1 - x2)'A'(y - A x2)
    term1 = np.dot(buf_vec, AyAz)
    # (x1 - x2)'(x1 - x2)
    term2 = np.square(buf_vec).sum()

    logger.debug("term1: %s", term1)
    logger.debug("term2: %s", term2)

    return -term1 + c * term2 / 2


class PySparseImagingResults:
    def __init__(self, nx, ny, initialimage=None):
        self.nx = nx
        self.ny = ny
        nn = self.nx * self.ny
        self.xinit = np.empty(nn, dtype=float)
        if initialimage is None:
            self.xinit[:] = 0
        else:
            self.xinit[:] = initialimage
        self.xout = np.empty([], dtype=float)
        self.mfista_result: PyMfistaResults | None = None

    @property
    def image(self):
        img = self.xout.reshape((self.nx, self.ny))
        return img
