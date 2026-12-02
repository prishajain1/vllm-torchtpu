# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The tensor-parallel mesh for jax ops that take a TP-sharded operand."""

from __future__ import annotations

from typing import Any

import torch
from vllm.distributed.parallel_state import get_tp_group

TP_AXIS_NAME = "tp"


def build_tp_mesh(tp_size: int) -> Any:
    """A one-axis JAX mesh whose position ``i`` is TP rank ``i``.

    Raises:
      NotImplementedError: The TP group is not the whole torch.distributed
        world in rank order, as under pipeline parallelism.
    """
    ranks = tuple(get_tp_group().ranks)
    world_size = torch.distributed.get_world_size()
    if ranks != tuple(range(tp_size)) or world_size != tp_size:
        raise NotImplementedError(
            f"a TP mesh needs the {tp_size} TP ranks to be the whole "
            f"torch.distributed world in rank order, got ranks {list(ranks)} in "
            f"a world of {world_size}"
        )
    from torch.tpu.pallas import get_pallas_mesh

    return get_pallas_mesh(axis_names=(TP_AXIS_NAME,))
