# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

from .cdna4.types import Cdna4Config
from .rdna3.types import Rdna3Config
from .rdna4.types import Rdna4Config


@dataclass(frozen=True, kw_only=True)
class Schedule:
    config: Cdna4Config | Rdna3Config | Rdna4Config | None
