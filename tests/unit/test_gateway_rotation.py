"""主网关模型轮换：每次分析换一个，游标持久化，重启继续。"""
from __future__ import annotations


import pytest

from pa_agent.ai.gateway_pool import (
    GATEWAY_ROTATION_POOL,
    next_rotation_model,
)


@pytest.fixture()
def state_file(tmp_path, monkeypatch):
    path = tmp_path / "ark_rotation_state.json"
    monkeypatch.setattr("pa_agent.ai.gateway_pool.rotation_state_path", lambda: path)
    return path


def test_rotation_cycles_in_requested_order(state_file):
    got = [next_rotation_model(state_file) for _ in range(3)]
    assert got == ["kimi-k3-1-pro-261024",
                   "deepseek-v4-1-flash-economy-261017",
                   "doubao-seed-2-1-lite-260915"]


def test_rotation_wraps_around(state_file):
    n = len(GATEWAY_ROTATION_POOL)
    got = [next_rotation_model(state_file) for _ in range(n + 2)]
    assert got[n] == got[0]
    assert got[n + 1] == got[1]


def test_cursor_survives_new_process(state_file):
    first = next_rotation_model(state_file)
    # 新调用方重新读文件即可继续（模拟重启）
    second = next_rotation_model(state_file)
    assert first != second
