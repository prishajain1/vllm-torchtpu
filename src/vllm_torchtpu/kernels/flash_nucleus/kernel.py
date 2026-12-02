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
"""FlashNucleus: sample from an LM head without materializing all logits.

One pass over the LM head reduces each row's logits to a small monoid: the
softmax normalizer, the argmax, and the largest few logits of every vector
lane together with a bound ``theta`` on everything that was dropped. Shards
merge their monoids with one small all-gather. The sampler then draws from the
candidates above ``theta`` and certifies, per row, that this is an exact draw
from the top-k / top-p distribution. Rows it cannot certify, which need a
wide or flat distribution, are recomputed from full logits a few rows at a
time.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.flash_nucleus.common import (
    INT32_MAX,
    LANE_WIDTH,
    FlashNucleusConfig,
    GumbelWinner,
    Sample,
    SamplingParams,
    ShardMonoid,
    candidates_per_shard,
    inverse_temperature,
    project_logits,
)
from vllm_torchtpu.kernels.flash_nucleus.fallback import exact_fallback
from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import (
    is_pallas_supported,
    shard_monoid_pallas,
)
from vllm_torchtpu.kernels.flash_nucleus.sampler import sample_certified
from vllm_torchtpu.kernels.flash_nucleus.xla_monoid import shard_monoid_xla
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _shard_monoid(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    params: SamplingParams,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    config: FlashNucleusConfig,
) -> ShardMonoid:
    """Reduces this shard's logits with the Pallas kernel where it applies."""
    if jax.default_backend() == "tpu":
        if is_pallas_supported(x.dtype, weight.dtype, x.shape[1]):
            return shard_monoid_pallas(
                x,
                weight,
                inv_temp,
                params.seed0,
                params.seed1,
                vocab_start,
                num_padding,
                config=config,
            )
        logger.warning_once(
            "FlashNucleus: the fused Pallas kernel needs bfloat16 or float32 "
            "operands and a hidden size that is a multiple of %d, got x %s %s and "
            "weight %s; using the XLA path, which writes the shard logits to HBM.",
            LANE_WIDTH,
            x.dtype,
            x.shape,
            weight.dtype,
        )
    return shard_monoid_xla(
        project_logits(x, weight, config),
        inv_temp,
        params.seed0,
        params.seed1,
        vocab_start,
        num_padding,
        k_lane=config.k_lane,
        with_gumbel=config.with_gumbel,
    )


def _merge_shards(
    monoid: ShardMonoid, inv_temp: jax.Array, tp_axis_name: str, k_lane: int
) -> ShardMonoid:
    """Merges the monoids of all TP shards with a single all-gather."""
    tp_size = lax.axis_size(tp_axis_name)
    batch, num_local = monoid.cand_logits.shape
    num_sent = candidates_per_shard(tp_size, k_lane)

    cand_logits, cand_ids, theta = monoid.cand_logits, monoid.cand_ids, monoid.theta
    if num_sent < num_local:
        neg_logits, cand_ids = lax.sort_key_val(
            -cand_logits, cand_ids, dimension=-1, is_stable=True
        )
        # The best candidate left behind bounds everything not sent.
        theta = jnp.maximum(theta, -neg_logits[:, num_sent])
        cand_logits, cand_ids = -neg_logits[:, :num_sent], cand_ids[:, :num_sent]

    scalars = [monoid.max_logit, monoid.sum_exp, theta, monoid.greedy_id]
    if monoid.gumbel is not None:
        scalars.extend(monoid.gumbel)
    fields = [field[:, None] for field in scalars] + [cand_logits, cand_ids]
    packed = jnp.concatenate(
        [lax.bitcast_convert_type(field, jnp.int32) for field in fields], axis=-1
    )
    gathered = lax.all_gather(packed, tp_axis_name, axis=1)

    def unpack(column: int, like: jax.Array, width: int = 1) -> jax.Array:
        field = gathered[:, :, column : column + width]
        return lax.bitcast_convert_type(field, like.dtype)

    max_logits = unpack(0, monoid.max_logit)[:, :, 0]
    sum_exps = unpack(1, monoid.sum_exp)[:, :, 0]
    thetas = unpack(2, theta)[:, :, 0]
    greedy_ids = unpack(3, monoid.greedy_id)[:, :, 0]

    max_logit = jnp.max(max_logits, axis=-1)
    rescale = jnp.exp((max_logits - max_logit[:, None]) * inv_temp[:, None])
    is_max_shard = max_logits == max_logit[:, None]

    gumbel = None
    if monoid.gumbel is not None:
        noisy_max, token_id, logit = (
            unpack(4 + i, field)[:, :, 0] for i, field in enumerate(monoid.gumbel)
        )
        winner = jnp.argmax(noisy_max, axis=-1)[:, None]
        gumbel = GumbelWinner(
            *(
                jnp.take_along_axis(field, winner, axis=-1)[:, 0]
                for field in (noisy_max, token_id, logit)
            )
        )
    first_cand = len(scalars)
    return ShardMonoid(
        max_logit=max_logit,
        sum_exp=jnp.sum(sum_exps * rescale, axis=-1),
        theta=jnp.max(thetas, axis=-1),
        greedy_id=jnp.min(jnp.where(is_max_shard, greedy_ids, INT32_MAX), axis=-1),
        cand_logits=unpack(first_cand, cand_logits, num_sent).reshape(batch, -1),
        cand_ids=unpack(first_cand + num_sent, cand_ids, num_sent).reshape(batch, -1),
        gumbel=gumbel,
    )


def flash_nucleus_sample(
    x: jax.Array,
    weight: jax.Array,
    params: SamplingParams,
    u_cand: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    config: FlashNucleusConfig,
    tp_axis_name: str | None = None,
) -> Sample:
    """Samples one token per row from ``softmax(lm_head(x) / T)`` under top-k / top-p.

    Call it directly for an unsharded LM head, or inside ``jax.shard_map`` with
    ``tp_axis_name`` set when the vocabulary is sharded along that mesh axis.
    All arguments except ``weight``, ``vocab_start`` and ``num_padding`` must
    then be identical on every shard.

    Args:
      x: ``[batch, hidden]`` final hidden states.
      weight: This shard's LM-head weight, ``[shard_vocab, hidden]`` (or
        transposed, see ``config``).
      params: Per-row sampling parameters.
      u_cand: ``[batch, >= num_candidates(tp_size, k_lane)]`` float32 uniforms
        in ``[0, 1)``.
      vocab_start: Scalar global token id of this shard's first row.
      num_padding: Scalar count of padding rows at the end of ``weight``.
      config: Static description of the head.
      tp_axis_name: Mesh axis the vocabulary is sharded along, if any.
    """
    inv_temp = inverse_temperature(params.temperatures)
    shard_vocab = weight.shape[1] if config.weight_transposed else weight.shape[0]
    vocab_size = shard_vocab - num_padding.astype(jnp.int32).reshape(())
    monoid = _shard_monoid(
        x, weight, inv_temp, params, vocab_start, num_padding, config
    )
    if tp_axis_name is not None:
        vocab_size = lax.psum(vocab_size, tp_axis_name)
        monoid = _merge_shards(monoid, inv_temp, tp_axis_name, config.k_lane)

    fast = sample_certified(monoid, params, inv_temp, u_cand, vocab_size)
    needs_fallback = ~fast.certified | (params.need_rank & ~fast.rank_exact)
    tokens, log_probs, ranks = lax.cond(
        jnp.any(needs_fallback),
        lambda: exact_fallback(
            x,
            weight,
            params,
            inv_temp,
            fast,
            needs_fallback,
            vocab_start,
            num_padding,
            vocab_size,
            config=config,
            tp_axis_name=tp_axis_name,
        ),
        lambda: (fast.tokens, fast.log_probs, fast.ranks),
    )
    return Sample(
        tokens=tokens, log_probs=log_probs, ranks=ranks, certified=fast.certified
    )
