"""Shared validation for real-valued numerical inputs."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def real_array(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def vector(values: ArrayLike, name: str) -> FloatArray:
    array = real_array(values, name)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


def training_data(
    x: ArrayLike, y: ArrayLike, *, min_nodes: int, increasing: bool = False
) -> tuple[FloatArray, FloatArray]:
    nodes, values = vector(x, "x"), vector(y, "y")
    if nodes.size != values.size:
        raise ValueError("x and y must have the same length")
    if nodes.size < min_nodes:
        raise ValueError(f"at least {min_nodes} training nodes are required")
    if increasing:
        if np.any(nodes[1:] <= nodes[:-1]):
            raise ValueError("x nodes must be strictly increasing")
    elif np.unique(nodes).size != nodes.size:
        raise ValueError("x nodes must be distinct")
    return nodes, values
