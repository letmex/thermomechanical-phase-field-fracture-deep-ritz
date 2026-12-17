"""Optimizer construction shared by the training blocks.

RPROP is the optimizer of every block.  On CUDA it is built with
``capturable=True``: torch's default update applies the sign rule with
boolean-mask assignments (``sign[sign.gt(0)] = etaplus`` ...), and each of
those needs a device-to-host synchronisation, three per parameter tensor and
step (24 per mechanics epoch and 48 per phase epoch with the 4x800 / 8x256
networks).  The capturable update
applies the same three rules with ``torch.where`` in the same order, so the
parameter trajectory is bitwise identical; its step counter lives on the
device instead of the host, which the RPROP update does not use.  CPU
tensors do not support the capturable update and keep the default one.
"""

import torch


def rprop(params, lr, step_sizes):
    """``torch.optim.Rprop(params, lr, step_sizes)``, capturable on CUDA."""
    params = list(params)
    capturable = bool(params) and all(param.is_cuda for param in params)
    optimizer = torch.optim.Rprop(params, lr=lr, step_sizes=step_sizes,
                                  capturable=capturable)
    # A fresh optimizer is built for every block; torch would warn once per
    # instance that a capturable optimizer runs outside graph capture.
    optimizer._warned_capturable_if_run_uncaptured = True
    return optimizer
