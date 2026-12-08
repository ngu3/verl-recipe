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
"""Unit tests for non-blocking, configurable-depth sandbox lookahead in deepswe_tpu."""

from __future__ import annotations

import sys
import types

import pytest

# Keep the unit test self-contained even in environments without uni-agent installed.
if "uni_agent" not in sys.modules:
    uni_agent_mod = types.ModuleType("uni_agent")
    sandbox_mod = types.ModuleType("uni_agent.sandbox")
    sandbox_base_mod = types.ModuleType("uni_agent.sandbox.base")
    tasks_mod = types.ModuleType("uni_agent.tasks")
    sandbox_base_mod.SandboxConfig = object
    tasks_mod.TaskConfigResolver = object
    sys.modules["uni_agent"] = uni_agent_mod
    sys.modules["uni_agent.sandbox"] = sandbox_mod
    sys.modules["uni_agent.sandbox.base"] = sandbox_base_mod
    sys.modules["uni_agent.tasks"] = tasks_mod

from deepswe_tpu.sandbox_lookahead import LookaheadBatches, WarmPools


def _make_pools() -> tuple[WarmPools, list[tuple[dict[str, int], bool]], list[list[str]]]:
    prewarms: list[tuple[dict[str, int], bool]] = []
    unwarms: list[list[str]] = []

    def prewarm(images: dict[str, int], *, wait: bool = True, timeout: float | None = None, **kwargs: object) -> dict:
        del timeout, kwargs
        prewarms.append((dict(images), wait))
        return {img: True for img in images} if wait else {}

    def unwarm(images: list[str], **kwargs: object) -> None:
        del kwargs
        unwarms.append(sorted(images))

    return WarmPools(prewarm, unwarm), prewarms, unwarms


def test_warm_pools_nonblock_and_blocking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    pools, prewarms, unwarms = _make_pools()
    try:
        pools.start("b1", {("img1", "{}"): 2})
        pools.wait("b1")
        assert prewarms == [({"img1": 2}, False)]
        assert pools.stats() == (1, 1)

        monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "")
        pools.start("b2", {("img2", "{}"): 3})
        pools.wait("b2")
        assert prewarms[-1] == ({"img2": 3}, True)
    finally:
        pools.close()
    assert sorted(img for group in unwarms for img in group) == ["img1", "img2"]


def test_lookahead_depth_and_prompt_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "3")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "6")
    pools, _, _ = _make_pools()
    fetched = iter(range(1, 20))

    def fetch() -> int:
        return next(fetched)

    def reqs(batch: int) -> dict[tuple[str, str], int]:
        return {(f"img-{batch}", "{}"): 1}

    la = LookaheadBatches(fetch, reqs, pools)
    try:
        la.prime()
        assert [b for _, b in la._ahead_queue] == [1]

        # Warmup batch (e.g. 2 steps) fetched outside lookahead preserves prompt order, then fills ahead to depth=3.
        la.warm_now(0, 2.0)
        assert [b for _, b in la._ahead_queue] == [1, 2, 3]
        assert la.next_batch() == 1
        assert [b for _, b in la._ahead_queue] == [2, 3, 4]
        assert la.next_batch() == 2
        assert [b for _, b in la._ahead_queue] == [3, 4, 5]
    finally:
        pools.close()


def test_fractional_step_accounting_prevents_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "1")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "10")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_FRAC_ACCOUNTING", "1")
    pools, _, _ = _make_pools()
    counter = iter(range(100))
    la = LookaheadBatches(lambda: next(counter), lambda b: {(f"img-{b}", "{}"): 1}, pools)
    try:
        # Four quarter-step refills equal 1.0 total training step: one finish_oldest() must drain all four.
        for i in range(4):
            la.warm_now(10 + i, 0.25)
        assert len(la._handed_out) == 4
        la.finish_oldest()
        assert len(la._handed_out) == 0
    finally:
        pools.close()


def test_high_water_fuse_evicts_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "1")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "3")
    pools, _, _ = _make_pools()
    counter = iter(range(100))
    la = LookaheadBatches(lambda: next(counter), lambda b: {(f"img-{b}", "{}"): 1}, pools)
    try:
        for _ in range(5):
            la.next_batch()
        assert len(la._handed_out) == 3
        assert la._fuse_evictions == 2
    finally:
        pools.close()


@pytest.mark.parametrize("mode", ["unset", "empty"])
def test_empty_and_unset_env_vars_match_stock_upstream_defaults(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    # Both unset and empty strings (as pinned by run_qwen3_5_397b_deepswe.sh) must behave identically to stock:
    # blocking wait=True, depth=1, fuse disabled (max_handed_out=0), and legacy per-entry finish_oldest().
    for var in (
        "VERL_SANDBOX_LOOKAHEAD_NONBLOCK",
        "VERL_SANDBOX_LOOKAHEAD_DEPTH",
        "VERL_SANDBOX_MAX_HANDED_OUT",
        "VERL_SANDBOX_LOOKAHEAD_FRAC_ACCOUNTING",
    ):
        if mode == "unset":
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, "")

    pools, prewarms, _ = _make_pools()
    counter = iter(range(100))
    la = LookaheadBatches(lambda: next(counter), lambda b: {(f"img-{b}", "{}"): 1}, pools)
    try:
        assert la._depth == 1
        assert la._max_handed_out() == 0
        la.prime()
        assert prewarms == [({"img-0": 1}, True)]

        # Fuse disabled: handing out 5 batches evicts nothing.
        for _ in range(5):
            la.next_batch()
        assert len(la._handed_out) == 5
        assert la._fuse_evictions == 0

        # Legacy integer-step accounting: one finish_oldest() pops only one fractional entry, not all four.
        la._handed_out.clear()
        for i in range(4):
            la.warm_now(50 + i, 0.25)
        assert len(la._handed_out) == 4
        la.finish_oldest()
        assert len(la._handed_out) == 3
    finally:
        pools.close()
