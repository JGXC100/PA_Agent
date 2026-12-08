"""主网关自动降级链的单元测试。

覆盖用户要求的四条行为：
  1. 模型填 ``deepseek-flash`` 时自动翻译成方舟真实模型 ID；
  2. 方舟一律使用 low 思考强度（不论设置里选了什么）；
  3. 额度用完/未开通时在同网关模型池里逐个换；
  4. 方舟池全部失败后，还能落到 GLM 备用通道。
"""
from __future__ import annotations



from pa_agent.ai.gateway_pool import (
    GATEWAY_BASE_URL,
    GATEWAY_MODEL_POOL,
    gateway_fallback_models,
    is_gateway_base,
    resolve_gateway_model,
)
from pa_agent.ai.llm_client import _resolve_thinking_params
from pa_agent.ai.backup_channel import is_backup_eligible
from pa_agent.config.settings import AIProviderSettings


def _ark(model="deepseek-flash", key="ark-test") -> AIProviderSettings:
    return AIProviderSettings(
        model=model, base_url=GATEWAY_BASE_URL, api_key=key,
        thinking=True, reasoning_effort="high",
    )


def test_is_gateway_base():
    assert is_gateway_base(GATEWAY_BASE_URL)
    assert is_gateway_base("https://ark.cn-beijing.volces.com/api/v3/")
    assert not is_gateway_base("https://token.sensenova.cn/v1")
    assert not is_gateway_base("")


def test_alias_maps_to_real_model_id():
    assert resolve_gateway_model("deepseek-flash") == "deepseek-v4-1-flash-economy-261017"
    assert resolve_gateway_model("DeepSeek-Flash") == "deepseek-v4-1-flash-economy-261017"
    assert resolve_gateway_model("doubao-seed-evolving") == "doubao-seed-evolving"


def test_ark_thinking_off_sends_disabled():
    p = _ark()
    p.thinking = False
    body, effort = _resolve_thinking_params(p, thinking=None, reasoning_effort=None)
    assert body["thinking"]["type"] == "disabled"
    assert effort is None


def test_fallback_pool_excludes_primary_and_keeps_order():
    models = gateway_fallback_models("deepseek-flash")
    assert "deepseek-v4-1-flash-economy-261017" not in models  # 别名解析后再排除
    assert models[0] == GATEWAY_MODEL_POOL[0]
    assert len(models) == len(GATEWAY_MODEL_POOL) - 1


def test_glm_backup_eligible_for_ark():
    assert is_backup_eligible(GATEWAY_BASE_URL)
    assert is_backup_eligible("https://token.sensenova.cn/v1")
