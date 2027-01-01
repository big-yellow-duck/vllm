# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute a gfx950 schedule with packed weights and interleaved FP16 factors."""

import torch

from .types import Cdna4Config, MfmaConfig, W4A16Config


def _project(config: Cdna4Config, x, qw, factors, peak):
    if isinstance(config, W4A16Config):
        from .w4a16.mfma import w4a16_mfma

        return w4a16_mfma(x, qw, factors, config)
    from .w4a8.quantize import act_quant

    if isinstance(config, MfmaConfig):
        from .w4a8.mfma import w4a8_mfma

        return w4a8_mfma(*act_quant(x, peak), qw, factors, config)
    from .w4a8.staged import w4a8_staged

    return w4a8_staged(*act_quant(x, peak, config.quant_rows), qw, factors, config)


def run(config: Cdna4Config, x, weights, peak):
    qw, ws, off = weights
    # Packing makes adjacent FP16 views. Offloading or independently copying
    # the parameters can break that pairing while preserving their values.
    if (
        ws.stride() != (ws.size(1) * 2, 2)
        or ws.storage_offset() % 2
        or off.stride() != ws.stride()
        or off.data_ptr() != ws.data_ptr() + ws.element_size()
    ):
        ws = torch.stack((ws, off), dim=-1)

    # Raw buffers have 32-bit byte offsets. Tile unusually long sequences
    # before forming the input and partial-result descriptors.
    m, k = x.shape
    limit = min(65535, (2**31 - 1) // max(2 * k, 4 * qw.shape[0]))
    if m <= limit:
        return _project(config, x, qw, ws, peak)
    return torch.cat(
        [
            _project(
                config,
                x[i : i + limit],
                qw,
                ws,
                peak[i : i + limit] if peak is not None else None,
            )
            for i in range(0, m, limit)
        ]
    )
