# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense HIP Octave on RDNA4 and gfx1100/gfx1151 D128, compiled before graph capture."""

from .geometry import OctaveGeometry
from .tuned import TunedHipOctave

__all__ = ["OctaveGeometry", "TunedHipOctave"]
