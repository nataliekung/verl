# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""GPU test: distillation teacher scoring that starts at the last prompt row.

Two samples of one prompt are scored one after the other, as the teacher sees them during
on-policy distillation. Their responses share a short prefix, which is the case where an
unbounded prefix-cache hit would cover response rows and drop their scores.

bf16 scores already move by up to ~0.2 when only the batch composition changes, so the
scores are not compared bf16 to bf16. A float32 engine scores every prompt row as the
reference; scoring from prompt_logprob_start (which reads the cached prompt) must be as
close to it as full bf16 scoring is. The second sample must reuse the shared prompt KV up
to, but not past, the last prompt row.

Usage (one GPU):
  pytest tests/workers/rollout/rollout_vllm/test_vllm_teacher_prefill_scoring.py -v -s

Environment overrides:
  TEACHER_SCORING_MODEL_PATH - model (default ~/models/Qwen/Qwen2.5-0.5B-Instruct)
  TEACHER_SCORING_PROMPT_LEN - prompt tokens (default 1024)
  TEACHER_SCORING_RESPONSE_LEN - response tokens per sample (default 256)
  TEACHER_SCORING_GPU_MEMORY_UTILIZATION - per engine (default 0.15, two engines share the GPU)
"""

import os

import numpy as np
import pytest
import vllm
from packaging import version
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from verl.workers.rollout.vllm.utils.vllm_utils import extract_prompt_logprobs

pytestmark = pytest.mark.skipif(
    version.parse(vllm.__version__) < version.parse("0.34.0"),
    reason="prompt_logprob_start with prompt_logprobs needs vLLM >= 0.34",
)

MODEL_PATH = os.path.expanduser(os.getenv("TEACHER_SCORING_MODEL_PATH", "~/models/Qwen/Qwen2.5-0.5B-Instruct"))
PROMPT_LEN = int(os.getenv("TEACHER_SCORING_PROMPT_LEN", "1024"))
RESPONSE_LEN = int(os.getenv("TEACHER_SCORING_RESPONSE_LEN", "256"))
GPU_MEMORY_UTILIZATION = float(os.getenv("TEACHER_SCORING_GPU_MEMORY_UTILIZATION", "0.15"))
SHARED_RESPONSE_PREFIX = 32
TOPK = 8
# Measured on H200 (vLLM 0.34.0, Qwen2.5-0.5B): both bf16 paths sit within 1% of each other
# against float32, on the mean and the p99 error.
ERROR_RATIO = 1.1


def _llm(dtype: str) -> LLM:
    max_len = PROMPT_LEN + RESPONSE_LEN + 1
    return LLM(
        MODEL_PATH,
        dtype=dtype,
        enable_prefix_caching=True,
        max_logprobs=TOPK,
        max_model_len=max_len,
        # One sequence per step keeps the float32 logits of the memory profile small.
        max_num_batched_tokens=max_len,
        max_num_seqs=1,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enforce_eager=True,
        seed=0,
    )


@pytest.fixture(scope="module")
def engines():
    return {"float32": _llm("float32"), "bfloat16": _llm("bfloat16")}


def _sequences(vocab_size: int) -> list[list[int]]:
    rng = np.random.default_rng(0)
    prompt = rng.integers(100, vocab_size, PROMPT_LEN).tolist()
    shared = rng.integers(100, vocab_size, SHARED_RESPONSE_PREFIX).tolist()
    tail_len = RESPONSE_LEN - SHARED_RESPONSE_PREFIX
    return [prompt + shared + rng.integers(100, vocab_size, tail_len).tolist() for _ in range(2)]


def _score(llm: LLM, sequences: list[list[int]], k: int, from_last_prompt_row: bool):
    kwargs = {}
    if from_last_prompt_row:
        kwargs = {"prompt_logprob_start": PROMPT_LEN - 1, "skip_reading_prefix_cache": False}
    params = SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=k, detokenize=False, **kwargs)
    llm.reset_prefix_cache()
    ids, logprobs, cached = [], [], []
    # One request at a time, so the second sample can only reuse what the first one left in the cache.
    for sequence in sequences:
        output = llm.generate([TokensPrompt(prompt_token_ids=sequence)], params, use_tqdm=False)[0]
        rows = {}
        extract_prompt_logprobs(output, k, rows, prompt_logprob_start=params.prompt_logprob_start)
        response = slice(PROMPT_LEN - 1, PROMPT_LEN + RESPONSE_LEN - 1)
        ids.append(np.array(rows["prompt_ids"][response]))
        logprobs.append(np.array(rows["prompt_logprobs"][response], dtype=np.float64))
        cached.append(output.num_cached_tokens)
    if k:
        # Compare top-k values rank by rank: ids can swap on near ties.
        logprobs = [-np.sort(-lp, axis=-1) for lp in logprobs]
    return np.stack(ids), np.stack(logprobs), cached


def _error(logprobs: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    error = np.abs(logprobs - reference)
    return float(error.mean()), float(np.quantile(error, 0.99))


@pytest.mark.parametrize("k", [0, TOPK])
def test_scoring_from_last_prompt_row_is_as_accurate_as_full_scoring(engines, k):
    bf16 = engines["bfloat16"]
    sequences = _sequences(bf16.llm_engine.model_config.get_vocab_size())
    block_size = bf16.llm_engine.vllm_config.cache_config.block_size
    ref_ids, ref_logprobs, _ = _score(engines["float32"], sequences, k, from_last_prompt_row=False)
    full_ids, full_logprobs, full_cached = _score(bf16, sequences, k, from_last_prompt_row=False)
    ids, logprobs, cached = _score(bf16, sequences, k, from_last_prompt_row=True)

    full_mean, full_p99 = _error(full_logprobs, ref_logprobs)
    mean, p99 = _error(logprobs, ref_logprobs)
    print(
        f"k={k}: cached {full_cached} -> {cached}; error vs float32 mean {full_mean:.4f} -> {mean:.4f}, "
        f"p99 {full_p99:.4f} -> {p99:.4f}"
    )
    assert full_cached == [0, 0]
    assert mean <= ERROR_RATIO * full_mean
    assert p99 <= ERROR_RATIO * full_p99
    if k == 0:
        # The scored token is the given one, so ids must match exactly.
        np.testing.assert_array_equal(ids, ref_ids)
        np.testing.assert_array_equal(full_ids, ref_ids)

    assert cached[0] == 0
    # The hit is block-aligned and must stop at the last prompt row, never inside the response.
    assert PROMPT_LEN - 1 - block_size < cached[1] <= PROMPT_LEN - 1
