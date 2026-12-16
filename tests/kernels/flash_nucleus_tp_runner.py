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
"""Runs ``flash_nucleus_sample`` over a TP-sharded vocabulary on host CPU devices.

Usage: ``flash_nucleus_tp_runner.py <dir>``. Every ``<name>.in.npz`` in the
directory holds one batch; the ``Sample`` is written to ``<name>.out.npz``. The
weight is ``[tp, shard_vocab, hidden]`` and ``vocab_start`` / ``num_padding``
are ``[tp]``. The process must start with at least ``tp`` CPU devices.
"""

import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.flash_nucleus import (
    FlashNucleusConfig,
    SamplingParams,
    flash_nucleus_sample,
)

TP_AXIS = "tp"


def sample_sharded(batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tp, shard_vocab, hidden = batch["weight"].shape
    config = FlashNucleusConfig(
        weight_transposed=False,
        logit_dtype=jnp.float32,
        with_gumbel=bool(batch["with_gumbel"]),
    )
    mesh = Mesh(np.array(jax.devices("cpu")[:tp]), (TP_AXIS,))

    def per_shard(x, weight, params, u_cand, vocab_start, num_padding):
        return flash_nucleus_sample(
            x,
            weight,
            params,
            u_cand,
            vocab_start[0],
            num_padding[0],
            config=config,
            tp_axis_name=TP_AXIS,
        )

    sharded = jax.jit(
        jax.shard_map(
            per_shard,
            mesh=mesh,
            in_specs=(P(), P(TP_AXIS, None), P(), P(), P(TP_AXIS), P(TP_AXIS)),
            out_specs=P(),
            check_vma=False,
        )
    )
    sample = sharded(
        batch["x"],
        batch["weight"].reshape(tp * shard_vocab, hidden),
        SamplingParams(*(batch[field] for field in SamplingParams._fields)),
        batch["u_cand"],
        batch["vocab_start"],
        batch["num_padding"],
    )
    return {field: np.asarray(value) for field, value in sample._asdict().items()}


if __name__ == "__main__":
    for path in sorted(pathlib.Path(sys.argv[1]).glob("*.in.npz")):
        with np.load(path) as batch:
            sample = sample_sharded(dict(batch))
        np.savez(path.with_name(path.name.replace(".in.npz", ".out.npz")), **sample)
