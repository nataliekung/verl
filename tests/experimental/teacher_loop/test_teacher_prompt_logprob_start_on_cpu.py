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
"""Check that teacher scoring requests start at the last prompt row only when that is safe."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager
from verl.workers.config import DistillationConfig, DistillationLossConfig
from verl.workers.config.distillation import DistillationTeacherModelConfig
from verl.workers.config.rollout import RolloutConfig
from verl.workers.rollout.replica import TokenOutput

PROMPT = [11, 12, 13, 14]
RESPONSE = [21, 22, 23]


def _make_manager(use_topk: bool, topk: int = 4):
    loss = DistillationLossConfig(loss_mode="forward_kl_topk", topk=topk) if use_topk else DistillationLossConfig()
    distillation = DistillationConfig(
        enabled=True,
        n_gpus_per_node=1,
        nnodes=1,
        teacher_models={
            "teacher_model": DistillationTeacherModelConfig(
                model_path="synthetic-teacher",
                inference=RolloutConfig(name="vllm", tensor_model_parallel_size=1, temperature=1.0),
            )
        },
        distillation_loss=loss,
    )
    width = topk if use_topk else 1
    length = len(PROMPT) + len(RESPONSE)
    client = SimpleNamespace(
        generate=AsyncMock(
            return_value=TokenOutput(
                token_ids=[0],
                extra_fields={
                    "prompt_ids": [[7] * width for _ in range(length)],
                    "prompt_logprobs": [[-0.5] * width for _ in range(length)],
                },
            )
        )
    )
    clients = {key: client for key in distillation.teacher_models}
    manager = AsyncTeacherLLMServerManager(SimpleNamespace(distillation=distillation), clients)
    return manager, client


@pytest.mark.parametrize("use_topk,expected_prompt_logprobs", [(False, 0), (True, 4)])
async def test_text_request_scores_from_last_prompt_row(use_topk, expected_prompt_logprobs):
    manager, client = _make_manager(use_topk)
    teacher_ids, teacher_logprobs = await manager.compute_teacher_logprobs_single(
        sequence_ids=PROMPT + RESPONSE, prompt_length=len(PROMPT)
    )

    sampling_params = client.generate.call_args.kwargs["sampling_params"]
    assert sampling_params == {
        "max_tokens": 1,
        "temperature": 1.0,
        "prompt_logprobs": expected_prompt_logprobs,
        "prompt_logprob_start": len(PROMPT) - 1,
    }
    # Rows stay aligned with sequence_ids, so the padding and loss slicing are unchanged.
    expected_shape = (len(PROMPT) + len(RESPONSE), max(expected_prompt_logprobs, 1))
    assert teacher_ids.shape == teacher_logprobs.shape == expected_shape
    assert teacher_ids.dtype == torch.int32


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="no-prompt-length"),
        pytest.param({"prompt_length": len(PROMPT), "multi_modal_data": {"images": ["img"]}}, id="multi-modal"),
        pytest.param({"prompt_length": len(PROMPT), "mm_processor_output": [{}]}, id="mm-processor-output"),
        pytest.param({"prompt_length": len(PROMPT) + len(RESPONSE)}, id="empty-response"),
        pytest.param({"prompt_length": 0}, id="empty-prompt"),
    ],
)
async def test_unsafe_requests_score_every_row(kwargs):
    manager, client = _make_manager(use_topk=False)
    await manager.compute_teacher_logprobs_single(sequence_ids=PROMPT + RESPONSE, **kwargs)

    assert "prompt_logprob_start" not in client.generate.call_args.kwargs["sampling_params"]
