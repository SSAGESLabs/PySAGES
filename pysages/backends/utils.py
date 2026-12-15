# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

import ctypes
import importlib

import numba
import numpy
from numpy.ctypeslib import as_ctypes_type

from pysages.typing import JaxArray
from pysages.utils import dispatch, unsafe_buffer_pointer


def cupy_helpers():
    """Returns two methods:

    `sync` -- for synchronizing the current CUDA stream
    `view` -- to wrap a `JaxArray` as a `cupy.ndarray`
    """
    cupy = importlib.import_module("cupy")
    dlpack = importlib.import_module("jax.dlpack")

    def _sync():
        """Synchronizes the current cupy's CUDA stream."""
        cupy.cuda.get_current_stream().synchronize()

    def _view(x: JaxArray):
        """Wraps a view of `x: JaxArray` as a `cupy.ndarray`."""
        return cupy.from_dlpack(dlpack.to_dlpack(x))

    return _sync, _view


@dispatch
def view(array: JaxArray):
    """Return a writable view of a JAX DeviceArray."""
    # NOTE: We need a more general strategy to handle
    # `SharedDeviceArray`s and `GlobalDeviceArray`s.
    ptype = ctypes.POINTER(as_ctypes_type(array.dtype))
    addr = unsafe_buffer_pointer(array)
    ptr = ctypes.cast(ctypes.c_void_p(addr), ptype)
    return numba.carray(ptr, array.shape)


@dispatch
def view(array: numpy.ndarray):  # noqa: F811 # pylint: disable=C0116,E0102
    """Return a writable view of a numpy.ndarray."""
    ptype = ctypes.POINTER(as_ctypes_type(array.dtype))
    addr = array.__array_interface__["data"][0]
    ptr = ctypes.cast(ctypes.c_void_p(addr), ptype)
    return numba.carray(ptr, array.shape)


def cached_view(view):
    """
    Wraps `view` so that the view of an array is built once and reused while the array keeps
    the same buffer, shape and dtype. Meant for engine buffers, such as the forces of a
    simulation context, that live as long as the context and are written at every step.
    """
    cache = {}

    def cached(array):
        address = (
            array.ctypes.data if isinstance(array, numpy.ndarray) else unsafe_buffer_pointer(array)
        )
        key = (address, array.shape, array.dtype)
        if cache.get("key") != key:
            cache["key"], cache["view"] = key, view(array)
        return cache["view"]

    return cached
