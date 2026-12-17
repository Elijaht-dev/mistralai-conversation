"""Regression tests for reasoning controls through Home Assistant and the SDK."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx2
import pytest
from homeassistant.components import ai_task, conversation
from homeassistant.const import CONF_MODEL
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import intent
from homeassistant.setup import async_setup_component
from mistralai.client import Mistral

from custom_components.mistral_conversation.const import (
    CONF_REASONING_EFFORT,
    CONF_TEMPERATURE,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_CONVERSATION,
    MistralModel,
)
from tests.ha import MockConfigEntry, mock_llm_tools

from .helpers import completion_event


@pytest.fixture
def model() -> MistralModel:
    """Expose a model without reasoning, including its provider alias."""
    return MistralModel(
        id="ministral-14b-2512",
        aliases=("ministral-14b-latest",),
        function_calling=True,
        reasoning=False,
    )


@pytest.mark.parametrize(
    "subentry_type", [SUBENTRY_TYPE_CONVERSATION, SUBENTRY_TYPE_AI_TASK]
)
@pytest.mark.parametrize(
    ("model_id", "effort", "expected_effort"),
    [
        ("ministral-14b-2512", "none", None),
        ("ministral-14b-latest", "none", None),
        ("ministral-14b-latest", "invalid", None),
        ("custom-model", "none", None),
        ("custom-model", "high", "high"),
        ("reasoning-model", "none", "none"),
        ("reasoning-model", "high", "high"),
        ("ministral-14b-latest", "high", "model_no_reasoning"),
        ("ministral-14b-latest", "auto", None),
        ("custom-model", "auto", None),
        ("custom-model", "xhigh", "xhigh"),
        ("ft:mistral-5-nano:custom", "none", None),
        ("mistral-5-nano", "low", "low"),
        ("mistral-5-0-nano", "auto", None),
        ("mistral-5-flash", "high", "high"),
        ("mistral-5-0-flash", "max", "max"),
        ("mistral-5-nano", "none", "model_reasoning_effort"),
        ("mistral-5-flash", "medium", "model_reasoning_effort"),
        ("mistral-5-0-nano", "xhigh", "model_reasoning_effort"),
        ("mistral-5-0-flash", "minimal", "model_reasoning_effort"),
        ("reasoning-model", "low", "low"),
        ("ft:mistral-small-2603:custom", "low", "low"),
        ("mistral-small-latest", "auto", None),
        ("mistral-small-latest", "none", "none"),
        ("mistral-small-latest", "high", "high"),
        ("mistral-small-2603", "none", "none"),
        ("mistral-small-2603", "high", "high"),
        ("mistral-medium-3-5", "high", "high"),
        ("magistral-small-latest", "auto", None),
        ("magistral-medium-latest", "auto", None),
        ("magistral-small-latest", "none", "model_reasoning_effort"),
        ("magistral-medium-latest", "high", "model_reasoning_effort"),
    ]
    + [
        (model_id, effort, "model_reasoning_effort")
        for model_id in ("mistral-small-latest", "mistral-medium-3-5")
        for effort in ("minimal", "low", "medium", "xhigh")
    ],
)
async def test_reasoning_request_body(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_provider: MagicMock,
    model: MistralModel,
    subentry_type: str,
    model_id: str,
    effort: str,
    expected_effort: str | None,
) -> None:
    """Serialize only supported reasoning controls and reject invalid requests."""
    rejected = expected_effort in {"model_no_reasoning", "model_reasoning_effort"}
    subentry = next(
        item
        for item in mock_config_entry.subentries.values()
        if item.subentry_type == subentry_type
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={
            **subentry.data,
            CONF_MODEL: model_id,
            CONF_TEMPERATURE: 1.0 if model_id.startswith("mistral-5-") else 0.2,
            CONF_REASONING_EFFORT: effort,
        },
    )
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    mock_config_entry.runtime_data.async_set_updated_data(
        [
            model,
            MistralModel(id="reasoning-model", reasoning=True),
            MistralModel(
                id="mistral-5-nano", aliases=("mistral-5-0-nano",), reasoning=True
            ),
            MistralModel(
                id="mistral-5-flash", aliases=("mistral-5-0-flash",), reasoning=True
            ),
            MistralModel(
                id="mistral-small-2603",
                aliases=("mistral-small-latest", "magistral-small-latest"),
                reasoning=True,
            ),
            MistralModel(id="mistral-medium-3-5", reasoning=True),
            MistralModel(
                id="magistral-small-latest",
                aliases=("magistral-small-2509",),
                reasoning=True,
            ),
            MistralModel(
                id="magistral-medium-2509",
                aliases=("magistral-medium-latest",),
                reasoning=True,
            ),
        ]
    )

    bodies: list[dict[str, object]] = []

    async def respond(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if expected_effort is None:
            assert "reasoning_effort" not in body
        else:
            assert body["reasoning_effort"] == expected_effort
        chunk = completion_event(content="Hello", finish_reason="stop").data
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {chunk.model_dump_json()}\n\ndata: [DONE]\n\n",
        )

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client,
        Mistral(api_key="test-api-key", async_client=http_client) as client,
    ):
        mock_provider.chat.stream_async.side_effect = client.chat.stream_async
        if subentry_type == SUBENTRY_TYPE_AI_TASK:
            if rejected:
                with pytest.raises(HomeAssistantError) as raised:
                    await ai_task.async_generate_data(
                        hass,
                        task_name="Greeting",
                        entity_id="ai_task.mistral_ai_task",
                        instructions="Say hello",
                    )
                assert raised.value.translation_key == expected_effort
            else:
                task_result = await ai_task.async_generate_data(
                    hass,
                    task_name="Greeting",
                    entity_id="ai_task.mistral_ai_task",
                    instructions="Say hello",
                )
                assert task_result.data == "Hello"
        else:
            with mock_llm_tools([]):
                result = await conversation.async_converse(
                    hass,
                    "Say hello",
                    None,
                    Context(),
                    agent_id="conversation.mistral_conversation",
                )
            if rejected:
                assert result.response.response_type is intent.IntentResponseType.ERROR
            else:
                assert (
                    result.response.response_type
                    is intent.IntentResponseType.ACTION_DONE
                )
                assert result.response.speech["plain"]["speech"] == "Hello"

    if rejected:
        mock_provider.chat.stream_async.assert_not_awaited()
        assert bodies == []
    else:
        mock_provider.chat.stream_async.assert_awaited_once()
        assert len(bodies) == 1
        assert bodies[0]["model"] == model_id
        assert bodies[0]["temperature"] == subentry.data[CONF_TEMPERATURE]
    assert subentry.data[CONF_REASONING_EFFORT] == effort


@pytest.mark.parametrize("model_id", ["mistral-5-0-nano", "mistral-5-flash"])
async def test_mistral_5_rejects_saved_temperature_before_request(
    hass, mock_config_entry, mock_provider, model_id
):
    """A manually configured preview ID must not send an invalid temperature."""
    entry = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == SUBENTRY_TYPE_AI_TASK
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        entry,
        data={
            **entry.data,
            CONF_MODEL: model_id,
            CONF_REASONING_EFFORT: "auto",
            CONF_TEMPERATURE: 0.95,
        },
    )
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    with pytest.raises(HomeAssistantError) as raised:
        await ai_task.async_generate_data(
            hass,
            task_name="Greeting",
            entity_id="ai_task.mistral_ai_task",
            instructions="Say hello",
        )
    assert raised.value.translation_key == "model_temperature"
    mock_provider.chat.stream_async.assert_not_awaited()
