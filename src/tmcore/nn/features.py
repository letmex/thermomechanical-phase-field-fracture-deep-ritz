"""Network input features: unit-box normalization + multiscale Fourier map.

Input: physical coordinates (n, 2) in mm.  Output: (n, 2 + 4*len(freq))
features = [x_hat, y_hat, sin(pi*f*x_hat), cos(pi*f*x_hat) for f in freqs].
The default configuration uses freq = (1.0, 2.0, 4.0), i.e. 14 features.
"""

import functools
import math

import torch

from ..device_constants import device_constant


@functools.lru_cache(maxsize=256)
def _host_spans_positive(extrema, dtype):
    """Span check of host extrema in the coordinate dtype, done once on the
    CPU (the former check ran on the GPU tensor and synchronised every call)."""
    bounds = torch.as_tensor(extrema, dtype=dtype)
    return not bool(torch.any(bounds[:, 1] - bounds[:, 0] <= 0.0))


def unit_box_input(inp, domain_extrema):
    """Map mm coordinates to [-1, 1]^2 using the domain extrema."""
    if isinstance(domain_extrema, torch.Tensor):
        extrema = torch.as_tensor(domain_extrema, dtype=inp.dtype, device=inp.device)
        spans_positive = not bool(torch.any(extrema[:, 1] - extrema[:, 0] <= 0.0))
    else:
        # Host data (the configuration's extrema): validate on the CPU once
        # and reuse the cached device tensor of the same values.
        extrema = device_constant(domain_extrema, inp)
        spans_positive = _host_spans_positive(
            tuple(tuple(float(v) for v in row) for row in domain_extrema), inp.dtype)
    mins = extrema[:, 0]
    spans = extrema[:, 1] - extrema[:, 0]
    if not spans_positive:
        raise ValueError("domain_extrema must have positive ranges")
    return 2.0 * (inp - mins) / spans - 1.0


def network_input(inp, domain_extrema, frequencies=(1.0, 2.0, 4.0)):
    """Full mechanics/phase network input (14 columns for freqs 1, 2, 4)."""
    base = unit_box_input(inp, domain_extrema)
    features = [base]
    for frequency in frequencies:
        phase = math.pi * frequency * base
        features.extend((torch.sin(phase), torch.cos(phase)))
    return torch.cat(features, dim=1)
