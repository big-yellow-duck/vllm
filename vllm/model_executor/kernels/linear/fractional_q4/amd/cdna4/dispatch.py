# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute a gfx950 schedule with packed weights and interleaved FP16 factors."""

import torch

from .types import Cdna4Config, MfmaConfig, W4A16Config


def run(config: Cdna4Config, x, weights, peak):
    qw, first, second = weights
    # Offloading or copying parameters individually can separate the two
    # halves of the interleaved FP16 factors. Rejoin only in that case.
    factors = first
    if (
        not first.is_contiguous()
        or not second.is_contiguous()
        or second.data_ptr() != first.data_ptr() + first.nbytes
    ):
        factors = torch.cat((first, second))

    if isinstance(config, W4A16Config):
        from .w4a16.mfma import w4a16_mfma

        return w4a16_mfma(x, qw, factors, config)
    from .w4a8.quantize import act_quant

    if isinstance(config, MfmaConfig):
        from .w4a8.mfma import w4a8_mfma

        return w4a8_mfma(*act_quant(x, peak), qw, factors, config)
    from .w4a8.staged import w4a8_staged

    return w4a8_staged(*act_quant(x, peak, config.quant_rows), qw, factors, config)
