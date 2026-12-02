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
"""Tests for the fused Pallas backend of the FlashNucleus shard monoid."""

from __future__ import annotations

import dataclasses
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from vllm_torchtpu.kernels.flash_nucleus import kernel as kernel_module
from vllm_torchtpu.kernels.flash_nucleus.common import (
    LANE_WIDTH,
    SAMPLING_EPS,
    FlashNucleusConfig,
    SamplingParams,
    ShardMonoid,
    gumbel_noise,
    num_candidates,
    project_logits,
    threefry_uniform,
)
from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import (
    BlockSizes,
    _vmem_bytes,
    is_pallas_supported,
    lane_monoid_pallas,
    select_block_sizes,
    shard_monoid_pallas,
)
from vllm_torchtpu.kernels.flash_nucleus.xla_monoid import shard_monoid_xla

_MIB = 1 << 20
_BF16 = jnp.bfloat16
# The two backends add the softmax terms and the Gumbel noise in different
# orders.
_FLOAT32_RTOL = 1e-5


@dataclasses.dataclass(frozen=True)
class _Shard:
    """One LM-head shard and the static configuration it is reduced with."""

    batch: int
    vocab: int
    hidden: int
    num_padding: int = 0
    vocab_start: int = 0
    transposed: bool = False
    with_gumbel: bool = True
    k_lane: int = 4
    soft_cap: float | None = None
    scale: float = 1.0
    weight_dtype: DTypeLike = _BF16
    logit_dtype: DTypeLike = _BF16
    # Weight rows repeat with this period, which ties logits within and
    # across lanes.
    weight_period: int | None = None
    # Multiples of 1/4 and 1/8, so float32 dot products are exact in any
    # summation order; otherwise normal variates.
    exact_dot_products: bool = True

    @property
    def config(self) -> FlashNucleusConfig:
        return FlashNucleusConfig(
            weight_transposed=self.transposed,
            logit_dtype=self.logit_dtype,
            scale=self.scale,
            soft_cap=self.soft_cap,
            with_gumbel=self.with_gumbel,
            k_lane=self.k_lane,
        )


def _pallas_and_xla_monoids(
    shard: _Shard, blocks: BlockSizes | None, *, interpret: bool
) -> tuple[ShardMonoid, ShardMonoid]:
    """Reduces the same shard with both backends; no ``blocks`` picks them."""
    rng = np.random.default_rng(0)
    shape_x, shape_w = (shard.batch, shard.hidden), (shard.vocab, shard.hidden)
    if shard.exact_dot_products:
        x = rng.integers(-8, 9, shape_x) / 4
        weight = rng.integers(-8, 9, shape_w) / 8
    else:
        x = rng.normal(0.0, 1.0, shape_x)
        weight = rng.normal(0.0, 0.5, shape_w)
    if shard.weight_period is not None:
        weight = weight[np.arange(shard.vocab) % shard.weight_period]
    if shard.transposed:
        weight = weight.T
    x = jnp.asarray(x, _BF16)
    weight = jnp.asarray(weight, shard.weight_dtype)
    config = shard.config
    per_row = (
        jnp.asarray(rng.choice([1.0, 1.25, 0.5, 3.0], shard.batch), jnp.float32),
        jnp.asarray(rng.integers(0, 2**32, shard.batch, dtype=np.uint32)),
        jnp.asarray(rng.integers(0, 2**32, shard.batch, dtype=np.uint32)),
        jnp.int32(shard.vocab_start),
        jnp.int32(shard.num_padding),
    )

    def pallas(x: jax.Array, weight: jax.Array) -> ShardMonoid:
        if blocks is None:
            return shard_monoid_pallas(x, weight, *per_row, config=config)
        return lane_monoid_pallas(
            x, weight, *per_row, config=config, blocks=blocks, interpret=interpret
        )

    def xla(x: jax.Array, weight: jax.Array) -> ShardMonoid:
        return shard_monoid_xla(
            project_logits(x, weight, config),
            *per_row,
            k_lane=config.k_lane,
            with_gumbel=config.with_gumbel,
        )

    return jax.jit(pallas)(x, weight), jax.jit(xla)(x, weight)


def _candidates_above_theta(monoid: ShardMonoid) -> list[set[tuple[float, int]]]:
    return [
        {
            (float(logit), int(token))
            for logit, token in zip(logits, ids)
            if token >= 0 and logit > theta
        }
        for logits, ids, theta in zip(
            np.asarray(monoid.cand_logits),
            np.asarray(monoid.cand_ids),
            np.asarray(monoid.theta),
        )
    ]


def _assert_monoids_match(got: ShardMonoid, want: ShardMonoid) -> None:
    for field in ("max_logit", "theta", "greedy_id"):
        np.testing.assert_array_equal(
            getattr(got, field), getattr(want, field), err_msg=field
        )
    np.testing.assert_allclose(
        got.sum_exp, want.sum_exp, rtol=_FLOAT32_RTOL, err_msg="sum_exp"
    )
    assert got.cand_logits.shape == want.cand_logits.shape
    assert got.cand_ids.shape == want.cand_ids.shape
    assert _candidates_above_theta(got) == _candidates_above_theta(want)
    assert (got.gumbel is None) == (want.gumbel is None)
    if got.gumbel is not None and want.gumbel is not None:
        for field in ("token_id", "logit"):
            np.testing.assert_array_equal(
                getattr(got.gumbel, field),
                getattr(want.gumbel, field),
                err_msg=f"gumbel.{field}",
            )
        np.testing.assert_allclose(
            got.gumbel.noisy_max,
            want.gumbel.noisy_max,
            rtol=_FLOAT32_RTOL,
            err_msg="gumbel.noisy_max",
        )


_MULTI_TILE_SHARD = _Shard(13, 1024, 128, num_padding=37)
_HIDDEN_SPLIT_SHARD = _Shard(13, 1024, 384, num_padding=37, vocab_start=5000)


@pytest.mark.parametrize(
    ("shard", "blocks"),
    [
        pytest.param(
            _Shard(8, 256, 128, with_gumbel=False), (8, 256, 128), id="single_tile"
        ),
        pytest.param(
            _MULTI_TILE_SHARD, (8, 256, 128), id="vocab_tiles_row_padding_padded_tail"
        ),
        pytest.param(
            dataclasses.replace(_MULTI_TILE_SHARD, with_gumbel=False),
            (8, 256, 128),
            id="vocab_tiles_without_gumbel",
        ),
        pytest.param(_HIDDEN_SPLIT_SHARD, (8, 256, 128), id="hidden_split"),
        pytest.param(
            _Shard(16, 512, 256, transposed=True),
            (16, 128, 128),
            id="transposed_weight_hidden_split",
        ),
        pytest.param(
            _Shard(8, 512, 128, vocab_start=5000), (8, 256, 128), id="vocab_start"
        ),
        pytest.param(
            _Shard(8, 256, 128, num_padding=256, vocab_start=768),
            (8, 128, 128),
            id="all_padded_shard",
        ),
        pytest.param(
            _Shard(8, 512, 128, num_padding=200),
            (8, 128, 128),
            id="padding_spans_tiles",
        ),
        pytest.param(
            _Shard(8, 1000, 128, num_padding=13, vocab_start=77),
            (8, 256, 128),
            id="vocab_not_multiple_of_block",
        ),
        pytest.param(
            _Shard(8, 1000, 128, transposed=True),
            (8, 256, 128),
            id="transposed_vocab_not_multiple_of_block",
        ),
        pytest.param(
            _Shard(8, 100, 128, num_padding=3),
            (8, 128, 128),
            id="vocab_smaller_than_block",
        ),
        pytest.param(_Shard(8, 1024, 128, k_lane=1), (8, 256, 128), id="k_lane_1"),
        pytest.param(
            _Shard(8, 512, 128, soft_cap=30.0, scale=0.9),
            (8, 256, 128),
            id="soft_cap_and_scale",
        ),
        pytest.param(
            _Shard(8, 512, 128, weight_dtype=jnp.float32, logit_dtype=jnp.float32),
            (8, 256, 128),
            id="float32_weight_and_logits",
        ),
        pytest.param(
            _Shard(8, 1024, 128, weight_period=320), (8, 256, 128), id="tied_logits"
        ),
    ],
)
def test_interpreted_kernel_matches_xla_monoid(
    shard: _Shard, blocks: tuple[int, int, int]
) -> None:
    got, want = _pallas_and_xla_monoids(shard, BlockSizes(*blocks), interpret=True)
    _assert_monoids_match(got, want)


@pytest.mark.parametrize(
    ("x_dtype", "weight_dtype", "hidden_size", "supported"),
    [
        (jnp.bfloat16, jnp.bfloat16, 4096, True),
        (jnp.bfloat16, jnp.float32, 128, True),
        (jnp.float32, jnp.bfloat16, 3584, True),
        (jnp.float32, jnp.float32, 1024, True),
        (jnp.bfloat16, jnp.bfloat16, 100, False),
        (jnp.bfloat16, jnp.bfloat16, 4000, False),
        (jnp.float16, jnp.bfloat16, 4096, False),
        (jnp.bfloat16, jnp.float16, 4096, False),
        (jnp.bfloat16, jnp.int8, 4096, False),
    ],
)
def test_is_pallas_supported(
    x_dtype: DTypeLike, weight_dtype: DTypeLike, hidden_size: int, supported: bool
) -> None:
    assert is_pallas_supported(x_dtype, weight_dtype, hidden_size) == supported


# (batch, hidden, shard_vocab, x_itemsize, weight_itemsize, k_lane)
_HEAD_SHAPES = [
    (256, 4096, 32768, 2, 2, 4),
    (1024, 4096, 32768, 2, 2, 4),
    (1024, 4096, 32768, 4, 4, 4),
    (1024, 4096, 16032, 2, 4, 4),
    (1024, 3584, 38016, 2, 2, 4),
    (1024, 8192, 19008, 4, 2, 1),
    (13, 128, 1000, 2, 2, 4),
]
_VMEM_CAPACITIES_MIB = (128, 64, 32, 16, 8, 4, 2)


@pytest.mark.parametrize("shape", _HEAD_SHAPES)
@pytest.mark.parametrize("capacity_mib", _VMEM_CAPACITIES_MIB)
def test_selected_blocks_are_aligned_and_fit_vmem_budget(
    shape: tuple[int, ...], capacity_mib: int
) -> None:
    batch, hidden_size, _, x_itemsize, weight_itemsize, k_lane = shape
    capacity = capacity_mib * _MIB
    blocks = select_block_sizes(*shape, capacity)

    assert blocks.rows % 8 == 0
    assert blocks.vocab % LANE_WIDTH == 0
    assert blocks.hidden % LANE_WIDTH == 0
    assert hidden_size % blocks.hidden == 0
    num_row_blocks = -(-batch // blocks.rows)
    assert (num_row_blocks - 1) * blocks.rows < batch
    if blocks.rows > 8:
        used = _vmem_bytes(blocks, hidden_size, x_itemsize, weight_itemsize, k_lane)
        assert used <= 0.70 * capacity


@pytest.mark.parametrize("shape", _HEAD_SHAPES)
def test_row_block_never_grows_when_vmem_shrinks(shape: tuple[int, ...]) -> None:
    rows = [
        select_block_sizes(*shape, capacity_mib * _MIB).rows
        for capacity_mib in _VMEM_CAPACITIES_MIB
    ]
    assert rows == sorted(rows, reverse=True)


@pytest.mark.parametrize(
    ("shape", "capacity_mib", "blocks"),
    [
        # 128 MiB of VMEM allows an 8 MiB weight tile: 1024 x 4096 bfloat16.
        pytest.param(
            (256, 4096, 32768, 2, 2, 4), 128, (256, 1024, 4096), id="whole_hidden"
        ),
        pytest.param(
            (1024, 4096, 32768, 2, 2, 4),
            128,
            (512, 1024, 4096),
            id="batch_in_two_row_blocks",
        ),
        pytest.param(
            (300, 4096, 32768, 2, 2, 4),
            16,
            (152, 1024, 512),
            id="batch_split_into_equal_row_blocks",
        ),
        # The vocab block stays 1024 wide when it does not divide the shard.
        pytest.param(
            (64, 1024, 19008, 2, 2, 4), 128, (64, 1024, 1024), id="unaligned_vocab"
        ),
        pytest.param(
            (256, 3584, 38016, 2, 2, 4),
            128,
            (256, 1024, 3584),
            id="unaligned_vocab_whole_hidden",
        ),
        pytest.param(
            (256, 4096, 16032, 2, 4, 4),
            128,
            (256, 1024, 2048),
            id="float32_weight_halves_hidden",
        ),
        pytest.param(
            (1024, 4096, 16032, 2, 4, 4),
            128,
            (256, 1024, 2048),
            id="float32_matmul_caps_rows_at_256",
        ),
        pytest.param(
            (8, 128, 100, 2, 2, 4), 128, (8, 128, 128), id="shard_narrower_than_block"
        ),
        # A 512 KiB weight tile holds 1024 x 256 bfloat16 or 512 x 512.
        pytest.param(
            (256, 4096, 32768, 2, 2, 4),
            8,
            (128, 512, 512),
            id="narrower_vocab_doubles_hidden",
        ),
        pytest.param(
            (256, 4096, 32768, 2, 2, 4), 16, (256, 1024, 512), id="hidden_512_is_enough"
        ),
        pytest.param(
            (256, 256, 32768, 2, 2, 4),
            8,
            (128, 1024, 256),
            id="narrower_vocab_cannot_double_hidden",
        ),
    ],
)
def test_select_block_sizes(
    shape: tuple[int, ...], capacity_mib: int, blocks: tuple[int, int, int]
) -> None:
    assert select_block_sizes(*shape, capacity_mib * _MIB) == blocks


def _shard_monoid_for(hidden_size: int, dtype: DTypeLike) -> str:
    """Calls the dispatch on a tiny shard; the stubbed backends return names."""
    batch = 8
    seeds = jnp.zeros((batch,), jnp.uint32)
    params = SamplingParams(
        temperatures=jnp.ones((batch,), jnp.float32),
        top_k=jnp.zeros((batch,), jnp.int32),
        top_p=jnp.ones((batch,), jnp.float32),
        seed0=seeds,
        seed1=seeds,
        need_rank=jnp.zeros((batch,), bool),
    )
    return kernel_module._shard_monoid(
        jnp.ones((batch, hidden_size), dtype),
        jnp.ones((256, hidden_size), dtype),
        params.temperatures,
        params,
        jnp.int32(0),
        jnp.int32(0),
        FlashNucleusConfig(weight_transposed=False, logit_dtype=dtype),
    )


@pytest.mark.parametrize(
    ("backend", "hidden_size", "dtype", "used", "num_warnings"),
    [
        pytest.param("cpu", 128, jnp.bfloat16, "xla", 0, id="off_tpu"),
        pytest.param("tpu", 128, jnp.bfloat16, "pallas", 0, id="tpu_supported"),
        pytest.param("tpu", 100, jnp.bfloat16, "xla", 1, id="tpu_unaligned_hidden"),
        pytest.param("tpu", 128, jnp.float16, "xla", 1, id="tpu_float16"),
    ],
)
def test_shard_monoid_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    hidden_size: int,
    dtype: DTypeLike,
    used: str,
    num_warnings: int,
) -> None:
    pallas, xla, logger = mock.Mock(), mock.Mock(), mock.Mock()
    pallas.return_value, xla.return_value = "pallas", "xla"
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    monkeypatch.setattr(kernel_module, "shard_monoid_pallas", pallas)
    monkeypatch.setattr(kernel_module, "shard_monoid_xla", xla)
    monkeypatch.setattr(kernel_module, "logger", logger)

    assert _shard_monoid_for(hidden_size, dtype) == used
    assert pallas.call_count == (used == "pallas")
    assert xla.call_count == (used == "xla")
    assert logger.warning_once.call_count == num_warnings


@pytest.mark.tpu_test
@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("shard", "blocks"),
    [
        # Normal variates match exactly only while the hidden dimension is
        # not split, which holds for a 512 x 1024 weight tile.
        pytest.param(
            _Shard(64, 19008, 1024, vocab_start=19008, exact_dot_products=False),
            None,
            id="unaligned_vocab",
        ),
        pytest.param(
            _Shard(64, 16032, 1024, num_padding=32, exact_dot_products=False),
            None,
            id="unaligned_vocab_padded_tail",
        ),
        pytest.param(
            _HIDDEN_SPLIT_SHARD, BlockSizes(8, 256, 128), id="tiles_and_hidden_split"
        ),
    ],
)
def test_compiled_kernel_matches_xla_monoid(
    shard: _Shard, blocks: BlockSizes | None
) -> None:
    got, want = _pallas_and_xla_monoids(shard, blocks, interpret=False)
    _assert_monoids_match(got, want)


@dataclasses.dataclass(frozen=True)
class _Row:
    temperature: float
    top_k: int = 0
    top_p: float = 1.0
    need_rank: bool = False
    certified: bool = True
    # Six large logits share one lane, two more than a lane keeps.
    crowded_lane: bool = False


_CROWDED_LANE_LOGITS = (40.0, 39.0, 38.0, 37.0, 36.0, 35.0)
_ROWS = (
    _Row(0.0, need_rank=True),
    _Row(0.8, top_k=5),
    _Row(1.0, top_k=6, crowded_lane=True, certified=False),
    _Row(0.7, top_p=0.9),
    _Row(6.0, top_p=0.95, certified=False),
    _Row(1.0),
    _Row(1.5, need_rank=True),
    _Row(0.9, top_k=50, top_p=0.9, need_rank=True),
)


def _support(logits: np.ndarray, row: _Row, gumbel: np.ndarray) -> np.ndarray:
    """Mask of the tokens the row may return, from float64 logits."""
    tokens = np.arange(logits.size)
    if row.temperature <= SAMPLING_EPS:
        return tokens == np.argmax(logits)
    if row.top_k == 0 and row.top_p == 1.0:
        return tokens == np.argmax(logits / row.temperature + gumbel)
    keep = np.ones(logits.size, bool)
    if row.top_k > 0:
        keep = logits >= np.sort(logits)[-row.top_k]
    probs = np.where(keep, np.exp((logits - logits.max()) / row.temperature), 0.0)
    probs /= probs.sum()
    if row.top_p < 1.0:
        descending = np.sort(probs)[::-1]
        cutoff = descending[np.argmax(np.cumsum(descending) >= row.top_p)]
        keep &= probs >= cutoff
    return keep


@pytest.mark.tpu_test
@pytest.mark.tpu_test
def test_sample_through_pallas_matches_float64_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch, hidden, vocab, num_padding = len(_ROWS), 128, 2000, 16
    num_tokens = vocab - num_padding
    rng = np.random.default_rng(0)
    # One-hot hidden states make row b's logits column b of the weight.
    weight = rng.normal(0.0, 3.0, (vocab, hidden))
    weight[num_tokens:] = 100.0
    for index, row in enumerate(_ROWS):
        if row.crowded_lane:
            crowded = 5 + LANE_WIDTH * np.arange(len(_CROWDED_LANE_LOGITS))
            weight[crowded, index] = _CROWDED_LANE_LOGITS
    weight = jnp.asarray(weight, _BF16)
    x = jnp.eye(batch, hidden, dtype=_BF16)
    logits = np.asarray(weight[:num_tokens, :batch], np.float64).T

    params = SamplingParams(
        temperatures=jnp.asarray([row.temperature for row in _ROWS], jnp.float32),
        top_k=jnp.asarray([row.top_k for row in _ROWS], jnp.int32),
        top_p=jnp.asarray([row.top_p for row in _ROWS], jnp.float32),
        seed0=jnp.asarray(rng.integers(0, 2**32, batch, dtype=np.uint32)),
        seed1=jnp.asarray(rng.integers(0, 2**32, batch, dtype=np.uint32)),
        need_rank=jnp.asarray([row.need_rank for row in _ROWS]),
    )
    u_cand = jnp.asarray(rng.random((batch, num_candidates(1)), np.float32))
    config = FlashNucleusConfig(
        weight_transposed=False, logit_dtype=_BF16, with_gumbel=True
    )
    pallas = mock.Mock(wraps=shard_monoid_pallas)
    monkeypatch.setattr(kernel_module, "shard_monoid_pallas", pallas)

    sample = jax.jit(
        lambda *operands: kernel_module.flash_nucleus_sample(*operands, config=config)
    )(x, weight, params, u_cand, jnp.int32(0), jnp.int32(num_padding))

    assert pallas.call_count == 1
    np.testing.assert_array_equal(sample.certified, [row.certified for row in _ROWS])
    gumbel = np.asarray(
        gumbel_noise(
            threefry_uniform(
                params.seed0[:, None],
                params.seed1[:, None],
                jnp.arange(num_tokens)[None, :],
                jnp.arange(batch, dtype=jnp.uint32)[:, None],
            )
        ),
        np.float64,
    )
    tokens = np.asarray(sample.tokens)
    for index, row in enumerate(_ROWS):
        token, row_logits = tokens[index], logits[index]
        assert _support(row_logits, row, gumbel[index])[token], (index, token)
        temperature = row.temperature if row.temperature > SAMPLING_EPS else 1.0
        shifted = (row_logits - row_logits.max()) / temperature
        np.testing.assert_allclose(
            sample.log_probs[index],
            shifted[token] - np.log(np.sum(np.exp(shifted))),
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"log_prob of row {index}",
        )
        if row.need_rank:
            assert sample.ranks[index] == np.sum(row_logits >= row_logits[token])
