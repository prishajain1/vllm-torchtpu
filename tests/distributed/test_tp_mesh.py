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
"""``build_tp_mesh`` refuses layouts where mesh position is not TP rank."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import tp_mesh


@pytest.mark.parametrize(
    ("ranks", "world_size"),
    [
        ((0, 1), 4),  # one pipeline stage of two
        ((2, 3), 2),  # a later stage's ranks
        ((1, 0), 2),
    ],
)
def test_build_tp_mesh_refuses_a_group_that_is_not_the_world(
    monkeypatch, ranks, world_size
):
    monkeypatch.setattr(tp_mesh, "get_tp_group", lambda: SimpleNamespace(ranks=ranks))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)

    with pytest.raises(NotImplementedError, match=f"a world of {world_size}"):
        tp_mesh.build_tp_mesh(2)
