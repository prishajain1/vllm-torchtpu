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
"""TorchTPU bridge for the FlashNucleus sampling kernel.

``build_op`` registers the op at model load, since a jax op cannot be built
while ``torch.compile`` traces; ``flash_nucleus_op`` calls it from the graph.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu.distributed.tp_mesh import TP_AXIS_NAME, build_tp_mesh
from vllm_torchtpu.kernels.flash_nucleus import (
    FlashNucleusConfig,
    SamplingParams,
    flash_nucleus_sample,
)

_ops: dict[tuple[FlashNucleusConfig, int], Any] = {}


def _sample_fn(config: FlashNucleusConfig, tp_size: int):
    """``flash_nucleus_sample`` over flat operands, for one shard."""
    tp_axis_name = TP_AXIS_NAME if tp_size > 1 else None

    # torch_tpu reads the operand types from these annotations.
    def sample(
        x: jax.Array,
        weight: jax.Array,
        temperatures: jax.Array,
        top_k: jax.Array,
        top_p: jax.Array,
        seed0: jax.Array,
        seed1: jax.Array,
        need_rank: jax.Array,
        u_cand: jax.Array,
        vocab_start: jax.Array,
        num_padding: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        params = SamplingParams(
            temperatures=temperatures,
            top_k=top_k,
            top_p=top_p,
            # torch has no uint32; the seeds arrive as int32 bit patterns.
            seed0=lax.bitcast_convert_type(seed0, jnp.uint32),
            seed1=lax.bitcast_convert_type(seed1, jnp.uint32),
            need_rank=need_rank,
        )
        out = flash_nucleus_sample(
            x,
            weight,
            params,
            u_cand,
            vocab_start,
            num_padding,
            config=config,
            tp_axis_name=tp_axis_name,
        )
        return out.tokens, out.log_probs, out.ranks

    return sample


def _fake_outputs(x: torch.Tensor, *_: torch.Tensor) -> tuple[torch.Tensor, ...]:
    rows = x.shape[0]
    return (
        torch.empty((rows,), device=x.device, dtype=torch.int32),
        torch.empty((rows,), device=x.device, dtype=torch.float32),
        torch.empty((rows,), device=x.device, dtype=torch.int32),
    )


def build_op(config: FlashNucleusConfig, tp_size: int) -> None:
    """Registers the op for ``config`` on an LM head of ``tp_size`` shards.

    Raises:
      NotImplementedError: ``tp_size > 1`` and no TP mesh can be built.
    """
    key = (config, tp_size)
    if key in _ops:
        return
    sample = _sample_fn(config, tp_size)
    name = f"pallas::flash_nucleus_{len(_ops)}"
    if tp_size == 1:
        op = pallas.jax_op(name, sample)
    else:
        mesh = build_tp_mesh(tp_size)
        tp = P(TP_AXIS_NAME)
        weight_spec = P(None, TP_AXIS_NAME) if config.weight_transposed else tp
        # Only the weight and its shard bounds differ between ranks.
        in_specs = (P(), weight_spec, *(P(),) * 7, tp, tp)
        out_specs = (P(), P(), P())
        # torch_tpu annotates the partition specs as tuples of axis-name
        # tuples but takes PartitionSpecs, as other jax_op call sites pass.
        # pyrefly: ignore[no-matching-overload]
        op = pallas.jax_op(
            name,
            jax.shard_map(
                sample,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=False,
            ),
            mesh=mesh,
            input_partition_specs=in_specs,
            output_partition_specs=out_specs,
        )
    op.register_fake(_fake_outputs)
    _ops[key] = op


def flash_nucleus_op(
    config: FlashNucleusConfig,
    tp_size: int,
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed0: torch.Tensor,
    seed1: torch.Tensor,
    need_rank: torch.Tensor,
    u_cand: torch.Tensor,
    vocab_start: torch.Tensor,
    num_padding: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calls the op built by ``build_op(config, tp_size)``.

    Args:
      config: Static description of the head.
      tp_size: Number of shards of the LM head.
      x: ``[rows, hidden]`` hidden states.
      weight: This rank's LM-head weight.
      temperatures: ``[rows]`` float32.
      top_k: ``[rows]`` int32.
      top_p: ``[rows]`` float32.
      seed0: ``[rows]`` int32 bit pattern of a 32-bit seed.
      seed1: ``[rows]`` int32 bit pattern of a 32-bit seed.
      need_rank: ``[rows]`` bool.
      u_cand: ``[rows, num_candidates(tp_size)]`` float32 uniforms.
      vocab_start: ``[1]`` int32 global token id of this rank's first row.
      num_padding: ``[1]`` int32 padding rows at the end of this rank's weight.

    Returns:
      ``(tokens int32, log_probs float32, ranks int32)``, each ``[rows]``.
    """
    return _ops[(config, tp_size)](
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        seed0,
        seed1,
        need_rank,
        u_cand,
        vocab_start,
        num_padding,
    )
