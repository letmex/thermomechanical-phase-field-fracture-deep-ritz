"""Device tensors of host constants, built once per (value, dtype, device).

``torch.as_tensor(python_value, device="cuda")`` copies the value from host
memory and synchronises the CUDA stream.  The training loops did this with
the same constants in every epoch (domain extrema, lift values, Tref, eps_r,
Gc_II, quadrature constants): 14 host synchronisations per mechanics epoch
and 12 per phase epoch on the notched specimen.  ``device_constant`` returns the tensor of exactly that
``torch.as_tensor`` call, created on first use and shared afterwards, so
every value is bitwise unchanged.  The returned tensors are read-only by
convention: callers must not modify them in place.
"""

import functools

import torch


def _freeze(value):
    """Hashable form of a number or a nested sequence of numbers."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@functools.lru_cache(maxsize=4096)
def _cached(value, dtype, device):
    """The single place where a cached constant is materialised."""
    return torch.as_tensor(value, dtype=dtype, device=device)


def device_constant(value, like=None, *, dtype=None, device=None):
    """``torch.as_tensor(value, dtype, device)`` for a host constant, cached.

    ``like`` supplies dtype and device unless given explicitly; a dtype is
    required, so equal keys always describe equal tensors (3 and 3.0 share a
    key and give the same value once cast).  Tensor values bypass the cache
    (their contents may change) and are converted exactly as before.
    """
    dtype = like.dtype if dtype is None else dtype
    device = like.device if device is None else torch.device(device)
    if dtype is None:
        raise ValueError("device_constant needs an explicit dtype")
    if isinstance(value, torch.Tensor):
        return torch.as_tensor(value, dtype=dtype, device=device)
    frozen = _freeze(value)
    try:
        hash(frozen)
    except TypeError:   # e.g. a numpy array: convert without caching
        return torch.as_tensor(value, dtype=dtype, device=device)
    return _cached(frozen, dtype, device)
