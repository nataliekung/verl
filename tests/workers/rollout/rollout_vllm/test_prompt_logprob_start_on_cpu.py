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
"""Check that prompt logprobs scored from prompt_logprob_start stay aligned with the prompt tokens."""

from types import SimpleNamespace

import pytest
from vllm.logprobs import Logprob, create_prompt_logprobs

from verl.workers.rollout.vllm.utils.vllm_utils import extract_prompt_logprobs

PROMPT_LEN = 6
START = 3


def _output(rows: dict[int, dict[int, Logprob]], flat: bool):
    """Build vLLM-shaped prompt logprobs: position 0 and positions up to START are None."""
    prompt_logprobs = create_prompt_logprobs(flat)
    for position in range(1, PROMPT_LEN):
        prompt_logprobs.append(rows.get(position))
    return SimpleNamespace(prompt_logprobs=prompt_logprobs)


def _scored_rows(k: int) -> dict[int, dict[int, Logprob]]:
    rows = {}
    for position in range(START + 1, PROMPT_LEN):
        if k == 0:
            rows[position] = {100 + position: Logprob(logprob=-0.1 * position, rank=1)}
        else:
            rows[position] = {
                200 + rank * 10 + position: Logprob(logprob=-0.1 * position - rank, rank=rank)
                for rank in range(1, k + 1)
            }
    return rows


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("k", [0, 2])
def test_unscored_rows_are_zero_and_scored_rows_keep_their_position(flat, k):
    result = {}
    extract_prompt_logprobs(_output(_scored_rows(k), flat), k, result, prompt_logprob_start=START)

    width = max(k, 1)
    assert len(result["prompt_ids"]) == len(result["prompt_logprobs"]) == PROMPT_LEN
    # Row j holds the score of prompt token j + 1; rows before START and the last row are padding.
    for row in [*range(START), PROMPT_LEN - 1]:
        assert result["prompt_ids"][row] == [0] * width
        assert result["prompt_logprobs"][row] == [0.0] * width
    for row in range(START, PROMPT_LEN - 1):
        position = row + 1
        if k == 0:
            assert result["prompt_ids"][row] == [100 + position]
            assert result["prompt_logprobs"][row] == pytest.approx([-0.1 * position])
        else:
            assert result["prompt_ids"][row] == [200 + rank * 10 + position for rank in range(1, k + 1)]
            assert result["prompt_logprobs"][row] == pytest.approx([-0.1 * position - rank for rank in range(1, k + 1)])


@pytest.mark.parametrize("flat", [False, True])
def test_missing_scored_row_fails_instead_of_shifting(flat):
    rows = _scored_rows(0)
    del rows[START + 1]
    with pytest.raises(RuntimeError, match=f"position {START + 1}"):
        extract_prompt_logprobs(_output(rows, flat), 0, {}, prompt_logprob_start=START)
