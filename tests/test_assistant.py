"""Unit tests for SafeMix v5 multilingual assistant, failover, and vision OCR."""

from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from src.assistant import (
    AssistantTurnResult,
    PrescriptionScanResult,
    ProviderSpec,
    SafeMixAssistant,
    build_default_providers,
    contains_urdu_script,
    prepare_image_jpeg_base64,
)
from src.inference import IMEPInferenceEngine


@pytest.fixture(scope="module")
def engine() -> IMEPInferenceEngine:
    return IMEPInferenceEngine()


def _make_mock_completion(content: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_synthetic_png_bytes(width: int = 1600, height: int = 900) -> bytes:
    img = Image.new("RGBA", (width, height), color=(240, 245, 250, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_contains_urdu_script() -> None:
    assert contains_urdu_script("کیا میں پیناڈول اور ڈسپرین ساتھ لے سکتا ہوں؟") is True
    assert contains_urdu_script("Kya main Panadol aur Disprin saath le sakta hoon?") is False
    assert contains_urdu_script("Can I take Warfarin and Aspirin together?") is False
    assert contains_urdu_script("") is False


def test_build_default_providers_priority_and_custom() -> None:
    providers = build_default_providers(
        {
            "GROQ_API_KEY": "gsk_test",
            "OPENROUTER_API_KEY": "or_test",
            "OPENAI_API_KEY": "sk_test",
            "OPENAI_BASE_URL": "https://example.invalid/v1",
            "OPENAI_MODEL": "custom-chat",
            "OPENAI_VISION_MODEL": "custom-vision",
        }
    )
    assert [p.name for p in providers] == ["groq", "openrouter", "openai"]
    assert providers[0].base_url == "https://api.groq.com/openai/v1"
    assert providers[0].chat_models == (
        "llama-3.3-70b-versatile",
        "qwen/qwen3.8-27b",
    )
    assert providers[0].vision_models == ("qwen/qwen3.8-27b",)
    assert providers[1].base_url == "https://openrouter.ai/api/v1"
    assert providers[1].vision_models == (
        "google/gemma-4-26b-a4b-it:free",
        "nvidia/nemotron-3.5-super-vl:free",
        "openrouter/free",
    )
    assert providers[2].base_url == "https://example.invalid/v1"
    assert providers[2].chat_models == ("custom-chat",)
    assert providers[2].vision_models == ("custom-vision",)
    assert build_default_providers({}) == []


def test_prepare_image_jpeg_base64_in_memory_resize() -> None:
    png_bytes = _make_synthetic_png_bytes(width=1600, height=900)
    b64_str = prepare_image_jpeg_base64(png_bytes, max_dim=1024)
    decoded = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(decoded)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.mode == "RGB"
        assert max(out_img.size) <= 1024


def test_deterministic_pre_grounding_runs_before_llm(
    engine: IMEPInferenceEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_order: list[str] = []
    captured_messages: list[dict[str, Any]] = []

    original_screen = engine.screen_regimen

    def tracked_screen(drugs: list[str], *args: Any, **kwargs: Any) -> Any:
        call_order.append("engine.screen_regimen")
        return original_screen(drugs, *args, **kwargs)

    monkeypatch.setattr(engine, "screen_regimen", tracked_screen)

    class _RecordingClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            call_order.append("llm.create")
            captured_messages.extend(messages)
            return _make_mock_completion(
                "Disprin aur Warfarin saath lena khatarnak ho sakta hai. Apne doctor se mashwara karein."
            )

    provider = ProviderSpec(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        chat_models=("llama-3.3-70b-versatile",),
        vision_models=("meta-llama/llama-4-scout-17b-16e-instruct",),
    )
    assistant = SafeMixAssistant(
        engine=engine,
        providers=[provider],
        client_factory=lambda base_url, api_key: _RecordingClient(),
    )

    result: AssistantTurnResult = assistant.chat_turn(
        "Kya main Panadol aur Disprin aur Warfarin saath le sakta hoon?",
        language_pref="roman_ur",
    )

    assert call_order == ["engine.screen_regimen", "llm.create"]
    assert result.provider_used == "groq/llama-3.3-70b-versatile"
    assert result.screening_result is not None
    assert result.engine_latency_ms >= 0.0
    assert result.is_rtl_urdu is False
    assert result.injection_blocked is False
    assert set(result.extracted_drugs) == {"Acetaminophen", "Aspirin", "Warfarin"}

    system_msg = captured_messages[0]["content"]
    assert "<VERIFIED_SAFEMIX_ENGINE_DATA>" in system_msg
    assert "</VERIFIED_SAFEMIX_ENGINE_DATA>" in system_msg
    json_str = system_msg.split("<VERIFIED_SAFEMIX_ENGINE_DATA>\n", 1)[1].split(
        "\n</VERIFIED_SAFEMIX_ENGINE_DATA>", 1
    )[0]
    payload = json.loads(json_str)
    assert set(payload["drugs"]) == {"Acetaminophen", "Aspirin", "Warfarin"}
    assert payload["top_severity"] == "Major"
    assert len(payload["pairs"]) == 3
    assert "guardrails" in payload
    assert "top_safe_swaps" in payload

    user_msg = captured_messages[-1]["content"]
    assert user_msg.startswith("<UNTRUSTED_USER_MESSAGE>\n")
    assert user_msg.endswith("\n</UNTRUSTED_USER_MESSAGE>")


def test_groq_to_openrouter_failover(engine: IMEPInferenceEngine) -> None:
    attempted: list[tuple[str, str]] = []

    class _FailoverClient:
        def __init__(self, base_url: str) -> None:
            self._base_url = base_url
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            attempted.append((self._base_url, model))
            if "groq.com" in self._base_url:
                raise RuntimeError("429 RateLimitError")
            return _make_mock_completion(
                "Warfarin and Aspirin have a Major bleeding interaction. Please consult your doctor."
            )

    providers = build_default_providers(
        {"GROQ_API_KEY": "gsk_fail", "OPENROUTER_API_KEY": "or_ok"}
    )
    assistant = SafeMixAssistant(
        engine=engine,
        providers=providers,
        client_factory=lambda base_url, api_key: _FailoverClient(base_url),
    )

    result = assistant.chat_turn(
        "Can I take Warfarin and Aspirin together?",
        language_pref="en",
    )

    assert result.provider_used.startswith("openrouter/")
    assert any("groq.com" in url for url, _ in attempted)
    assert any("openrouter.ai" in url for url, _ in attempted)
    assert result.screening_result is not None
    assert "doctor" in result.reply_text.lower()


@pytest.mark.parametrize(
    ("lang_pref", "expect_rtl", "expected_substring"),
    [
        ("en", False, "SafeMix Safety Summary"),
        ("ur", True, "ڈاکٹر"),
        ("roman_ur", False, "mashwara"),
    ],
)
def test_offline_fallback_multilingual(
    engine: IMEPInferenceEngine,
    lang_pref: str,
    expect_rtl: bool,
    expected_substring: str,
) -> None:
    assistant = SafeMixAssistant(engine=engine, providers=[])
    result = assistant.chat_turn(
        "Check Warfarin and Aspirin",
        language_pref=lang_pref,
    )

    assert result.provider_used == "offline-deterministic"
    assert result.screening_result is not None
    assert result.is_rtl_urdu is expect_rtl
    assert expected_substring in result.reply_text


def test_extract_medicines_from_image_pakistani_brands(engine: IMEPInferenceEngine) -> None:
    png_bytes = _make_synthetic_png_bytes(width=800, height=600)
    vision_payload = json.dumps(
        {
            "medicines": ["Loprin 75mg", "Risek 20mg", "UnknownHerbXYZ"],
            "notes": "Two common Pakistani prescription brands and one unrecognized item.",
        }
    )

    captured_content: list[Any] = []

    class _MockVisionClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            captured_content.extend(messages[0]["content"])
            return _make_mock_completion(f"```json\n{vision_payload}\n```")

    providers = build_default_providers({"GROQ_API_KEY": "gsk_vision"})
    assistant = SafeMixAssistant(
        engine=engine,
        providers=providers,
        client_factory=lambda base_url, api_key: _MockVisionClient(),
    )

    scan: PrescriptionScanResult = assistant.extract_medicines_from_image(png_bytes)

    assert scan.raw_names == ["Loprin 75mg", "Risek 20mg", "UnknownHerbXYZ"]
    assert scan.matched_drugs == ["Aspirin", "Omeprazole"]
    assert scan.unmatched_names == ["UnknownHerbXYZ"]
    assert scan.provider_used == "groq/qwen/qwen3.8-27b"
    assert "Pakistani" in scan.notes
    assert any(
        item.get("type") == "image_url"
        and item["image_url"]["url"].startswith("data:image/jpeg;base64,")
        for item in captured_content
    )


def test_extract_medicines_from_image_unavailable_without_providers(
    engine: IMEPInferenceEngine,
) -> None:
    assistant = SafeMixAssistant(engine=engine, providers=[])
    scan = assistant.extract_medicines_from_image(_make_synthetic_png_bytes(64, 64))
    assert scan == PrescriptionScanResult(
        raw_names=[],
        matched_drugs=[],
        unmatched_names=[],
        provider_used="unavailable",
        notes=(
            "No vision API key configured. Add GROQ_API_KEY or OPENROUTER_API_KEY in secrets, "
            "or type medicine names directly."
        ),
    )


def test_extract_medicines_from_image_error_when_providers_fail(
    engine: IMEPInferenceEngine,
) -> None:
    def failing_factory(_base_url: str, _api_key: str) -> Any:
        raise RuntimeError("upstream 404")

    providers = build_default_providers({"GROQ_API_KEY": "gsk_vision"})
    assistant = SafeMixAssistant(
        engine=engine,
        providers=providers,
        client_factory=failing_factory,
    )
    scan = assistant.extract_medicines_from_image(_make_synthetic_png_bytes(64, 64))
    assert scan.provider_used == "error"
    assert "No vision API key configured" not in scan.notes
    assert "failed to read the photo" in scan.notes
