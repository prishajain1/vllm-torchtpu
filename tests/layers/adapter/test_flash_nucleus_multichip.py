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
"""FlashNucleus on a tensor-parallel LM head: one torchrun worker per chip
samples from its shard of a real ``ParallelLMHead``, and every rank's draw
is exact against the logits vLLM's ``LogitsProcessor`` gathers across TP."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.multichip, pytest.mark.spawns_tpu_workers]

REPO_ROOT = Path(__file__).resolve().parents[3]
WORLD_SIZE = 8
VOCAB = 2000  # padded to 2048: eight shards of 256, the last with 48 padding rows
ROWS = 8
# Tied for the greedy row, on shards 2 and 5; the lower id must win.
TIED_TOKENS = (700, 1500)
# The LM head keeps bfloat16 logits, or casts them up through head_dtype.
HEAD_DTYPES = (None, "float32")
LAUNCH_TIMEOUT_SECONDS = 480


def _check(rank: int) -> dict:
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import initialize_model_parallel

    from tests.layers.adapter.flash_nucleus_test_utils import (
        assert_exact_sample,
        exact_inputs,
        make_owner,
    )
    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.layers.adapter.sample import flash_nucleus
    from vllm_torchtpu.layers.adapter.sample.flash_nucleus import (
        FlashNucleusHead,
        FlashNucleusMode,
    )

    patch_registry.apply("worker_init")
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=WORLD_SIZE)
    table, hidden_states = exact_inputs(VOCAB, ROWS, torch.bfloat16, seed=10)
    hidden_states[0] = 1.0
    for token in TIED_TOKENS:
        table[token] = 1.0

    temperatures = torch.tensor([0.0, 1.0, 0.5, 0.25, 1.0, 2.0, 0.5, 1.0])
    # Row 6 asks for more than the candidates the ranks exchange.
    top_k = torch.tensor([0, 0, 5, 40, VOCAB, 0, 1500, 1], dtype=torch.int32)
    top_p = torch.tensor([1.0, 1.0, 1.0, 0.9, 0.5, 0.95, 0.9, 1.0])
    need_rank = torch.ones(ROWS, dtype=torch.bool)

    tokens = {}
    for head_dtype, mode in itertools.product(HEAD_DTYPES, FlashNucleusMode):
        owner = make_owner(
            table,
            head_dtype=head_dtype and getattr(torch, head_dtype),
            soft_cap=30.0,
            scale=0.9,
            disable_tp=False,
        ).to("tpu")
        head = flash_nucleus.resolve_head(owner, torch.bfloat16)
        assert isinstance(head, FlashNucleusHead) and head.tp_size == WORLD_SIZE, head
        flash_nucleus.build_ops(head)
        gen = torch.Generator().manual_seed(11)
        u = torch.rand((ROWS, flash_nucleus.rng_width(head)), generator=gen)

        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def full_logits(hidden_states, owner=owner):
            return owner.logits_processor(owner.lm_head, hidden_states)

        logits = full_logits(hidden_states.to("tpu")).cpu().float()
        assert logits.shape == (ROWS, VOCAB)

        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def run(*tensors, owner=owner, head=head, mode=mode):
            return flash_nucleus.sample(owner, head, mode, *tensors)

        out = run(
            *(t.to("tpu") for t in (hidden_states, temperatures, top_k, top_p, u)),
            need_rank.to("tpu"),
        )
        assert_exact_sample(
            logits,
            temperatures,
            top_k,
            top_p,
            out.token_ids.cpu()[:, 0],
            out.logprobs.logprobs.cpu()[:, 0],
            out.logprobs.selected_token_ranks.cpu(),
        )
        tokens[f"{head_dtype}/{mode.value}"] = out.token_ids.cpu()[:, 0].tolist()
    return tokens


def test_flash_nucleus_is_exact_on_a_tensor_parallel_head(tmp_path):
    from tests.distributed.tpu_test_utils import (
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env,
    )
    from vllm_torchtpu.layers.adapter.sample.flash_nucleus import FlashNucleusMode

    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        tmp_path,
        world_size=WORLD_SIZE,
        env=torchrun_worker_env(WORLD_SIZE),
        cwd=REPO_ROOT,
        timeout=LAUNCH_TIMEOUT_SECONDS,
    )
    checks = [
        result["check"]
        for result in read_worker_results(tmp_path, WORLD_SIZE, completed)
    ]
    for head_dtype, mode in itertools.product(HEAD_DTYPES, FlashNucleusMode):
        key = f"{head_dtype}/{mode.value}"
        tokens = checks[0][key]
        assert tokens[0] == min(TIED_TOKENS)
        assert all(check[key] == tokens for check in checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        # Run as a script: the repo root is not on sys.path.
        sys.path.insert(0, str(REPO_ROOT))
        from tests.distributed.tpu_test_utils import run_torchrun_worker

        run_torchrun_worker(args.result_dir, _check)
