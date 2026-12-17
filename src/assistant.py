"""SafeMix v5 multilingual clinical assistant with deterministic pre-grounding and vision OCR."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from PIL import Image

from src.catalog import resolve_free_text_drugs
from src.inference import IMEPInferenceEngine, RegimenScreeningResult

logger = logging.getLogger(__name__)

_URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_ROMAN_URDU_CUES = frozenset(
    {
        "kya",
        "main",
        "mein",
        "aur",
        "saath",
        "sath",
        "sakta",
        "sakti",
        "hoon",
        "hun",
        "hai",
        "hain",
        "dawai",
        "dawa",
        "goli",
        "lena",
        "le",
        "kha",
        "khana",
        "batao",
        "batain",
        "theek",
        "khatra",
    }
)
_SEVERITY_RANK: dict[str, int] = {"Major": 3, "Moderate": 2, "Minor": 1}

_VISION_UNAVAILABLE_NOTE = (
    "No vision API key configured. Add GROQ_API_KEY or OPENROUTER_API_KEY in secrets, "
    "or type medicine names directly."
)

_VISION_OCR_PROMPT = (
    "You are a clinical prescription reader. Read all medication names (brand or generic) "
    "visible on this prescription, medicine strip, or pill bottle. "
    'Return STRICT JSON only with no extra text: {"medicines": ["..."], "notes": "..."}. '
    "Include dosage if printed next to the medicine name, and keep notes brief."
)


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration for an OpenAI-compatible LLM chat and vision provider."""

    name: str
    base_url: str
    api_key: str
    chat_models: tuple[str, ...]
    vision_models: tuple[str, ...]


@dataclass(frozen=True)
class AssistantTurnResult:
    """Structured outcome of a single SafeMix assistant chat turn."""

    reply_text: str
    provider_used: str
    screening_result: RegimenScreeningResult | None
    extracted_drugs: list[str]
    is_rtl_urdu: bool
    engine_latency_ms: float


@dataclass(frozen=True)
class PrescriptionScanResult:
    """Structured outcome of prescription/pill-bottle image OCR and drug resolution."""

    raw_names: list[str]
    matched_drugs: list[str]
    unmatched_names: list[str]
    provider_used: str
    notes: str


def contains_urdu_script(text: str) -> bool:
    """Return True if ``text`` contains any Arabic/Urdu Unicode characters (U+0600..U+06FF)."""
    return bool(_URDU_SCRIPT_RE.search(text or ""))


def _get_secret(source: Mapping[str, str], key: str) -> str:
    """Read a trimmed string value from an environment/secrets mapping."""
    raw = source.get(key)
    return str(raw).strip() if raw is not None else ""


def build_default_providers(
    env_or_secrets: Mapping[str, str] | None = None,
) -> list[ProviderSpec]:
    """Build ordered LLM providers from ``env_or_secrets`` or ``os.environ``.

    Provider priority:
      1. Groq (``GROQ_API_KEY``)
      2. OpenRouter (``OPENROUTER_API_KEY``)
      3. Custom OpenAI-compatible endpoint (``OPENAI_API_KEY`` + optional
         ``OPENAI_BASE_URL``, ``OPENAI_MODEL``, ``OPENAI_VISION_MODEL``)
    """
    source: Mapping[str, str] = env_or_secrets if env_or_secrets is not None else os.environ
    providers: list[ProviderSpec] = []

    groq_key = _get_secret(source, "GROQ_API_KEY")
    if groq_key:
        providers.append(
            ProviderSpec(
                name="groq",
                base_url="https://api.groq.com/openai/v1",
                api_key=groq_key,
                chat_models=(
                    "llama-3.3-70b-versatile",
                    "meta-llama/llama-4-scout-17b-16e-instruct",
                ),
                vision_models=("meta-llama/llama-4-scout-17b-16e-instruct",),
            )
        )

    openrouter_key = _get_secret(source, "OPENROUTER_API_KEY")
    if openrouter_key:
        providers.append(
            ProviderSpec(
                name="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_key=openrouter_key,
                chat_models=(
                    "meta-llama/llama-3.3-70b-instruct:free",
                    "openrouter/free",
                ),
                vision_models=(
                    "meta-llama/llama-3.2-11b-vision-instruct:free",
                    "openrouter/free",
                ),
            )
        )

    openai_key = _get_secret(source, "OPENAI_API_KEY")
    if openai_key:
        base_url = _get_secret(source, "OPENAI_BASE_URL") or "https://api.openai.com/v1"
        chat_model = _get_secret(source, "OPENAI_MODEL") or "gpt-4o-mini"
        vision_model = _get_secret(source, "OPENAI_VISION_MODEL") or chat_model
        providers.append(
            ProviderSpec(
                name="openai",
                base_url=base_url,
                api_key=openai_key,
                chat_models=(chat_model,),
                vision_models=(vision_model,),
            )
        )

    return providers


def prepare_image_jpeg_base64(image_bytes: bytes, max_dim: int = 1024) -> str:
    """Convert raw image bytes strictly in-memory to an RGB JPEG base64 string."""
    if not image_bytes:
        raise ValueError("image_bytes must be non-empty.")
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        out_buf = io.BytesIO()
        rgb.save(out_buf, format="JPEG", quality=85, optimize=True)
        return base64.b64encode(out_buf.getvalue()).decode("ascii")


def _default_openai_client_factory(base_url: str, api_key: str) -> Any:
    """Construct a standard OpenAI-compatible SDK client with a 25-second timeout."""
    return OpenAI(base_url=base_url, api_key=api_key, timeout=25.0)


def _normalize_language_mode(language_pref: str, user_message: str) -> str:
    """Resolve language preference into 'en', 'ur', 'roman_ur', or 'auto'."""
    pref = (language_pref or "auto").strip().lower()
    if pref in {"en", "english"}:
        return "en"
    if pref in {"ur", "urdu", "اردو"} or "اردو" in pref or "urdu script" in pref:
        return "ur"
    if pref in {"roman_ur", "roman-ur", "roman urdu", "roman_urdu"}:
        return "roman_ur"
    if pref == "auto":
        if contains_urdu_script(user_message):
            return "ur"
        tokens = set(re.findall(r"[a-zA-Z]+", (user_message or "").lower()))
        if len(tokens & _ROMAN_URDU_CUES) >= 2:
            return "roman_ur"
    return "auto"


def _build_grounding_payload(result: RegimenScreeningResult) -> dict[str, Any]:
    """Serialize a RegimenScreeningResult into a compact verified JSON grounding payload."""
    max_risk = round(max((p.risk_index for p in result.pair_analyses), default=0.0), 4)
    if result.pair_analyses:
        top_pair = max(
            result.pair_analyses,
            key=lambda p: (_SEVERITY_RANK.get(p.severity_label, 0), p.risk_index),
        )
        top_severity = top_pair.severity_label
    else:
        top_severity = "None"

    pairs = [
        {
            "drug_a": p.drug_a,
            "drug_b": p.drug_b,
            "severity_label": p.severity_label,
            "known_ddinter_severity": p.known_ddinter_severity,
            "risk_index": round(p.risk_index, 4),
            "clinical_mechanism": p.clinical_mechanism,
        }
        for p in result.pair_analyses
    ]

    guardrails = {
        "atc_duplicates": [
            {
                "drug_a": a.drug_a,
                "drug_b": a.drug_b,
                "shared_code": a.shared_code,
                "class_description": a.class_description,
                "severity": a.severity,
            }
            for a in result.guardrails.atc_duplicates
        ],
        "lasa_alerts": [
            {
                "drug_a": a.drug_a,
                "drug_b": a.drug_b,
                "risk_tier": a.risk_tier,
                "note": a.note,
            }
            for a in result.guardrails.lasa_alerts
        ],
        "stacking_alerts": [
            {
                "rule_id": a.rule_id,
                "title": a.title,
                "drugs": list(a.drugs),
                "severity": a.severity,
                "mechanism": a.mechanism,
            }
            for a in result.guardrails.stacking_alerts
        ],
    }

    top_safe_swaps: list[dict[str, Any]] = []
    for orig_drug, recs in result.recommendations.items():
        for rec in recs[:2]:
            top_safe_swaps.append(
                {
                    "replace": orig_drug,
                    "with": rec.candidate_drug,
                    "new_regimen_max_risk": round(rec.new_regimen_max_risk, 4),
                    "delta_max_risk": round(rec.delta_max_risk, 4),
                    "clinical_note": rec.clinical_note,
                }
            )

    return {
        "drugs": list(result.drugs),
        "max_risk_index": max_risk,
        "top_severity": top_severity,
        "pairs": pairs,
        "guardrails": guardrails,
        "top_safe_swaps": top_safe_swaps,
    }


def _build_system_prompt(
    language_pref: str,
    extracted_drugs: list[str],
    grounding_payload: dict[str, Any] | None,
) -> str:
    """Construct the SafeMix clinical assistant system prompt with verified JSON grounding."""
    pref_norm = (language_pref or "auto").strip().lower()
    if pref_norm in {"en", "english"}:
        lang_instruction = "Respond in clear, simple English."
    elif pref_norm in {"ur", "urdu", "اردو"} or "اردو" in pref_norm or "urdu script" in pref_norm:
        lang_instruction = "Respond in clear, natural Urdu script (اردو)."
    elif pref_norm in {"roman_ur", "roman-ur", "roman urdu", "roman_urdu"}:
        lang_instruction = "Respond in clear, everyday Roman Urdu (Urdu written in Latin letters)."
    else:
        lang_instruction = (
            "Match the user's language automatically (English, Urdu script اردو, or Roman Urdu)."
        )

    if grounding_payload is not None:
        grounding_block = json.dumps(grounding_payload, ensure_ascii=False, indent=2)
    else:
        grounding_block = json.dumps(
            {
                "drugs": extracted_drugs,
                "status": "insufficient_drugs_for_screening",
                "note": "At least 2 recognized medicines are required to screen interactions.",
            },
            ensure_ascii=False,
            indent=2,
        )

    return (
        "You are SafeMix, a caring clinical medication safety assistant.\n"
        f"- Language: {lang_instruction}\n"
        "- Tone: Use warm, short, simple sentences suitable for an elderly patient. "
        "Avoid technical ML jargon unless the user explicitly asks for it.\n"
        "- Strict Grounding: Base ALL interaction severity, guardrail, and safer-alternative claims "
        "strictly on the verified SafeMix JSON grounding payload below. Never invent interactions, "
        "never contradict the SafeMix payload, and never invent alternative drugs not listed there.\n"
        "- Safety Reminder: Always remind the patient to consult their doctor or pharmacist "
        "before stopping, starting, or changing any prescribed medicine.\n\n"
        "VERIFIED SAFEMIX GROUNDING JSON:\n"
        f"{grounding_block}"
    )


def _format_offline_reply(
    screening_result: RegimenScreeningResult | None,
    extracted_drugs: list[str],
    lang_mode: str,
) -> str:
    """Generate a deterministic offline summary in English, Urdu, or Roman Urdu."""
    if lang_mode == "ur":
        if screening_result is None:
            found = "، ".join(extracted_drugs) if extracted_drugs else "کوئی نہیں"
            return (
                "براہ کرم کم از کم دو دوائیوں کے نام لکھیں تاکہ SafeMix ان کے باہمی اثرات چیک کر سکے۔\n"
                f"شناخت شدہ دوائیاں: {found}\n"
                "نوٹ: کوئی بھی دوا بند کرنے یا بدلنے سے پہلے اپنے ڈاکٹر یا فارماسسٹ سے مشورہ ضرور کریں۔"
            )
        payload = _build_grounding_payload(screening_result)
        lines = [
            f"SafeMix جانچ کا خلاصہ ({'، '.join(payload['drugs'])}) — سب سے زیادہ شدت: {payload['top_severity']} "
            f"(رسک انڈیکس: {payload['max_risk_index']:.2f}):"
        ]
        for pair in payload["pairs"][:5]:
            mech = f" — {pair['clinical_mechanism']}" if pair["clinical_mechanism"] else ""
            lines.append(
                f"• {pair['drug_a']} + {pair['drug_b']}: {pair['severity_label']} "
                f"(رسک {pair['risk_index']:.2f}){mech}"
            )
        if payload["guardrails"]["atc_duplicates"]:
            dups = ", ".join(
                f"{d['drug_a']} + {d['drug_b']}" for d in payload["guardrails"]["atc_duplicates"]
            )
            lines.append(f"• ایک ہی گروپ کی دوائیاں (Duplicate Therapy): {dups}")
        if payload["guardrails"]["lasa_alerts"]:
            lasas = ", ".join(
                f"{a['drug_a']} / {a['drug_b']}" for a in payload["guardrails"]["lasa_alerts"]
            )
            lines.append(f"• ملتے جلتے ناموں کی تنبیہ (LASA): {lasas}")
        if payload["top_safe_swaps"]:
            swap = payload["top_safe_swaps"][0]
            lines.append(
                f"• ممکنہ محفوظ متبادل: {swap['replace']} کی جگہ {swap['with']} "
                "(اپنے ڈاکٹر سے بات کریں)۔"
            )
        lines.append(
            "براہ کرم کوئی بھی تجویز کردہ دوا بند کرنے یا بدلنے سے پہلے اپنے ڈاکٹر یا فارماسسٹ سے مشورہ کریں۔"
        )
        return "\n".join(lines)

    if lang_mode == "roman_ur":
        if screening_result is None:
            found = ", ".join(extracted_drugs) if extracted_drugs else "koi nahi"
            return (
                "Barah-e-karam kam az kam 2 dawaiyon ke naam batain taake SafeMix un ka interaction check kar sake.\n"
                f"Pehchani gayi dawaiyan: {found}.\n"
                "Zaroori hidayat: Koi bhi dawa band karne ya badalne se pehle apne doctor ya pharmacist se zaroor mashwara karein."
            )
        payload = _build_grounding_payload(screening_result)
        lines = [
            f"SafeMix Check ({', '.join(payload['drugs'])}) — Top Severity: {payload['top_severity']} "
            f"(Risk Index: {payload['max_risk_index']:.2f}):"
        ]
        for pair in payload["pairs"][:5]:
            mech = f" — {pair['clinical_mechanism']}" if pair["clinical_mechanism"] else ""
            lines.append(
                f"- {pair['drug_a']} + {pair['drug_b']}: {pair['severity_label']} "
                f"(risk {pair['risk_index']:.2f}){mech}"
            )
        if payload["guardrails"]["atc_duplicates"]:
            dups = ", ".join(
                f"{d['drug_a']} + {d['drug_b']}" for d in payload["guardrails"]["atc_duplicates"]
            )
            lines.append(f"- Duplicate therapy alert (ek hi class ki dawaiyan): {dups}")
        if payload["guardrails"]["lasa_alerts"]:
            lasas = ", ".join(
                f"{a['drug_a']} / {a['drug_b']}" for a in payload["guardrails"]["lasa_alerts"]
            )
            lines.append(f"- Miltay jultay naam (LASA alert): {lasas}")
        if payload["top_safe_swaps"]:
            swap = payload["top_safe_swaps"][0]
            lines.append(
                f"- Mumkina mehfooz mutabadil: {swap['replace']} ki jagah {swap['with']} "
                "(doctor se pooch kar)."
            )
        lines.append(
            "Barah-e-karam koi bhi dawa band karne ya badalne se pehle apne doctor ya pharmacist se zaroor mashwara karein."
        )
        return "\n".join(lines)

    # Default: English
    if screening_result is None:
        found = ", ".join(extracted_drugs) if extracted_drugs else "none"
        return (
            "Please share at least 2 medicine names so SafeMix can check them for interactions.\n"
            f"Recognized so far: {found}.\n"
            "Reminder: Always speak with your doctor or pharmacist before stopping or changing any prescribed medicine."
        )
    payload = _build_grounding_payload(screening_result)
    lines = [
        f"SafeMix Safety Summary ({', '.join(payload['drugs'])}) — Top Severity: {payload['top_severity']} "
        f"(Risk Index: {payload['max_risk_index']:.2f}):"
    ]
    for pair in payload["pairs"][:5]:
        mech = f" — {pair['clinical_mechanism']}" if pair["clinical_mechanism"] else ""
        lines.append(
            f"- {pair['drug_a']} + {pair['drug_b']}: {pair['severity_label']} "
            f"(risk {pair['risk_index']:.2f}){mech}"
        )
    if payload["guardrails"]["atc_duplicates"]:
        dups = ", ".join(
            f"{d['drug_a']} + {d['drug_b']} ({d['shared_code']})"
            for d in payload["guardrails"]["atc_duplicates"]
        )
        lines.append(f"- Duplicate therapy warning: {dups}")
    if payload["guardrails"]["lasa_alerts"]:
        lasas = ", ".join(
            f"{a['drug_a']} / {a['drug_b']}" for a in payload["guardrails"]["lasa_alerts"]
        )
        lines.append(f"- Look-Alike Sound-Alike (LASA) warning: {lasas}")
    if payload["top_safe_swaps"]:
        swap = payload["top_safe_swaps"][0]
        lines.append(
            f"- Possible safer option to discuss with your doctor: replace {swap['replace']} with {swap['with']}."
        )
    lines.append(
        "Please consult your doctor or pharmacist before stopping or changing any prescribed medicine."
    )
    return "\n".join(lines)


def _parse_vision_json(raw_text: str) -> tuple[list[str], str]:
    """Parse strict JSON ``{"medicines": [...], "notes": "..."}`` robustly from LLM output."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            parsed = obj
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                parsed = None

    if parsed is None:
        raise ValueError(f"Vision response was not valid JSON: {raw_text[:200]!r}")

    raw_meds = parsed.get("medicines", [])
    if not isinstance(raw_meds, list):
        raw_meds = []
    meds = [str(item).strip() for item in raw_meds if str(item).strip()]
    notes = str(parsed.get("notes", "")).strip()
    return meds, notes


class SafeMixAssistant:
    """Multilingual clinical assistant grounded in deterministic IMEPInferenceEngine outputs."""

    def __init__(
        self,
        engine: IMEPInferenceEngine,
        providers: list[ProviderSpec] | None = None,
        client_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        """Initialize SafeMixAssistant with a screening engine, provider list, and client factory."""
        self.engine = engine
        self.providers: list[ProviderSpec] = (
            list(providers) if providers is not None else build_default_providers()
        )
        self._client_factory: Callable[[str, str], Any] = (
            client_factory or _default_openai_client_factory
        )

    def _merge_drugs(
        self,
        user_message: str,
        active_drugs: list[str] | None,
    ) -> list[str]:
        """Extract medicines from user text and merge with active regimen (deduplicated, max 5)."""
        available = self.engine.available_drugs()
        mentioned, _ = resolve_free_text_drugs(user_message, available)

        active_resolved: list[str] = []
        if active_drugs:
            active_resolved, _ = resolve_free_text_drugs(list(active_drugs), available)

        merged: list[str] = []
        seen: set[str] = set()
        for drug in [*mentioned, *active_resolved]:
            key = drug.strip().lower()
            if key and key not in seen:
                seen.add(key)
                merged.append(drug)
            if len(merged) >= 5:
                break
        return merged

    def chat_turn(
        self,
        user_message: str,
        active_drugs: list[str] | None = None,
        language_pref: str = "auto",
        chat_history: list[dict[str, str]] | None = None,
    ) -> AssistantTurnResult:
        """Execute one assistant turn with deterministic SafeMix pre-grounding and failover."""
        extracted_drugs = self._merge_drugs(user_message, active_drugs)

        screening_result: RegimenScreeningResult | None = None
        engine_latency_ms = 0.0
        grounding_payload: dict[str, Any] | None = None

        if len(extracted_drugs) >= 2:
            t0 = time.perf_counter()
            screening_result = self.engine.screen_regimen(extracted_drugs)
            engine_latency_ms = (time.perf_counter() - t0) * 1000.0
            grounding_payload = _build_grounding_payload(screening_result)

        system_prompt = _build_system_prompt(
            language_pref=language_pref,
            extracted_drugs=extracted_drugs,
            grounding_payload=grounding_payload,
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role", "")
                content = turn.get("content", "")
                if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": content.strip()})
        messages.append({"role": "user", "content": user_message})

        for provider in self.providers:
            for model in provider.chat_models:
                try:
                    client = self._client_factory(provider.base_url, provider.api_key)
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0.2,
                        max_tokens=700,
                    )
                    reply = (response.choices[0].message.content or "").strip()
                    if reply:
                        return AssistantTurnResult(
                            reply_text=reply,
                            provider_used=f"{provider.name}/{model}",
                            screening_result=screening_result,
                            extracted_drugs=extracted_drugs,
                            is_rtl_urdu=contains_urdu_script(reply),
                            engine_latency_ms=engine_latency_ms,
                        )
                except Exception as exc:
                    logger.warning(
                        "Chat provider %s/%s failed: %s",
                        provider.name,
                        model,
                        exc,
                    )

        lang_mode = _normalize_language_mode(language_pref, user_message)
        offline_text = _format_offline_reply(
            screening_result=screening_result,
            extracted_drugs=extracted_drugs,
            lang_mode=lang_mode,
        )
        return AssistantTurnResult(
            reply_text=offline_text,
            provider_used="offline-deterministic",
            screening_result=screening_result,
            extracted_drugs=extracted_drugs,
            is_rtl_urdu=contains_urdu_script(offline_text),
            engine_latency_ms=engine_latency_ms,
        )

    def extract_medicines_from_image(self, image_bytes: bytes) -> PrescriptionScanResult:
        """Extract medicine names from a prescription or pill-bottle photo in-memory."""
        b64_jpeg = prepare_image_jpeg_base64(image_bytes)
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VISION_OCR_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"},
                    },
                ],
            }
        ]

        for provider in self.providers:
            for model in provider.vision_models:
                try:
                    client = self._client_factory(provider.base_url, provider.api_key)
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0.0,
                        max_tokens=500,
                    )
                    content = (response.choices[0].message.content or "").strip()
                    raw_names, notes = _parse_vision_json(content)
                    matched_drugs, unmatched_names = resolve_free_text_drugs(
                        raw_names,
                        self.engine.available_drugs(),
                    )
                    return PrescriptionScanResult(
                        raw_names=raw_names,
                        matched_drugs=matched_drugs,
                        unmatched_names=unmatched_names,
                        provider_used=f"{provider.name}/{model}",
                        notes=notes,
                    )
                except Exception as exc:
                    logger.warning(
                        "Vision provider %s/%s failed: %s",
                        provider.name,
                        model,
                        exc,
                    )

        return PrescriptionScanResult(
            raw_names=[],
            matched_drugs=[],
            unmatched_names=[],
            provider_used="unavailable",
            notes=_VISION_UNAVAILABLE_NOTE,
        )
