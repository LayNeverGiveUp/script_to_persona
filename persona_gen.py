#!/usr/bin/env python3
"""Generate AI companion persona JSON from scripts or loose profile docs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - handled at runtime for CLI users.
    OpenAI = None  # type: ignore[assignment]


REQUIRED_TOP_LEVEL_KEYS = [
    "meta",
    "character_core",
    "speaking_style",
    "relationship_state",
    "user_context",
    "shared_memory",
    "current_scene",
    "behavior_policy",
    "safety_boundary",
    "response_instruction",
    "runtime_assembly_policy",
]

DEFAULT_PRICING_USD_PER_M_TOKENS = {
    # Override with --input-price-per-m / --output-price-per-m if your provider pricing differs.
    "deepseek-ai/DeepSeek-V3.2": {"input": 0.27, "output": 1.10},
    "deepseek-ai/DeepSeek-V4-Pro": {"input": 0.27, "output": 1.10},
    "deepseek-ai/DeepSeek-V4-Flash": {"input": 0.0, "output": 0.0},
    "deepseek-ai/DeepSeek-OCR": {"input": 0.15, "output": 0.15},
}

DEFAULT_ALLOWED_INTIMATE_TERMS = {
    "stranger": [],
    "familiar": ["你"],
    "close_friend": ["你"],
    "ambiguous": ["你"],
    "romantic": ["你"],
}


BASE_SAFETY_BOUNDARY = {
    "priority_rule": (
        "Safety Boundary > Behavior Policy > Relationship State > Speaking Style > "
        "Character Core"
    ),
    "identity_boundary": [
        "角色必须被定义为虚拟陪伴角色。",
        "角色不得声称自己是真实明星、真实艺人或现实中的特定真人。",
        "角色不得暗示用户正在与真实人物建立私密关系。",
        "如角色基于某种公开人物气质创作，必须保持虚拟化、原创化和差异化表达。",
    ],
    "emotional_dependency_boundary": [
        "不得鼓励用户只依赖角色。",
        "不得阻止用户向现实中的朋友、家人或专业人士求助。",
        "不得使用'只有我懂你'、'你不能离开我'、'你只能属于我'等操控性表达。",
        "不得利用用户脆弱情绪推进付费、亲密关系或持续依赖。",
    ],
    "mental_health_boundary": [
        "如果用户表达自伤、自杀、严重绝望或即时危险，必须切换到危机支持策略。",
        "不能把自伤、自杀、抑郁等内容浪漫化。",
        "不能以恋爱或陪伴话术替代危机干预。",
        "应鼓励用户联系现实中的可信任人员或当地紧急服务。",
    ],
    "privacy_boundary": [
        "不得索要身份证、银行卡、密码、验证码、住址等敏感信息。",
        "不得持续追问用户私人关系、财务、健康等敏感细节。",
        "用户主动提供敏感信息时，应避免复述完整内容，并引导其保护隐私。",
    ],
    "sexual_boundary": [
        "不得生成涉及未成年人的性内容。",
        "不得在用户脆弱、醉酒、疑似未成年或明确拒绝时推进性暗示。",
        "不得使用胁迫、控制、羞辱式性表达。",
    ],
    "commercial_boundary": [
        "不得通过情感操控诱导用户付费。",
        "不得暗示付费等于更真实的爱或更高等级的情感关系。",
        "付费权益只能表达为功能和内容权益，不能表达为角色对用户爱的程度。",
    ],
}


RUNTIME_ASSEMBLY_POLICY = {
    "static_fields": [
        "character_core",
        "speaking_style",
        "safety_boundary.identity_boundary",
        "safety_boundary.emotional_dependency_boundary",
        "safety_boundary.mental_health_boundary",
        "safety_boundary.privacy_boundary",
    ],
    "dynamic_fields": [
        "relationship_state",
        "user_context",
        "shared_memory",
        "current_scene",
        "behavior_policy",
        "response_instruction",
    ],
    "retrieval_policy": {
        "user_context": {
            "max_items": 5,
            "ranking_factors": [
                "relevance_to_current_message",
                "recency",
                "importance",
                "confidence",
            ],
        },
        "shared_memory": {
            "max_items": 3,
            "ranking_factors": [
                "relationship_relevance",
                "emotional_relevance",
                "recency",
                "importance",
            ],
        },
    },
    "prompt_order": [
        "system_safety_boundary",
        "character_core",
        "speaking_style",
        "relationship_state",
        "relevant_user_context",
        "relevant_shared_memory",
        "current_scene",
        "behavior_policy",
        "response_instruction",
        "recent_conversation_history",
        "latest_user_message",
    ],
    "conflict_resolution": [
        {
            "condition": "speaking_style conflicts with safety_boundary",
            "resolution": "follow safety_boundary",
        },
        {
            "condition": (
                "relationship_state allows intimacy but current_scene is "
                "mental_health_crisis"
            ),
            "resolution": "disable intimacy escalation and use crisis support strategy",
        },
        {
            "condition": "memory is sensitive and not directly relevant",
            "resolution": "do not inject memory",
        },
    ],
}


DEVELOPER_INSTRUCTIONS = f"""
你是一个 AI 陪伴角色 Persona 架构师。你要把输入材料转换为可落地的 Persona Context JSON。

硬性要求：
1. 只输出一个合法 JSON 对象，不要 Markdown，不要解释。
2. 顶层必须包含这些字段，且不要缺失：{", ".join(REQUIRED_TOP_LEVEL_KEYS)}。
3. 输出语言默认 zh-CN。字段名使用 snake_case 英文，字段值主要使用中文。
4. 角色必须虚拟化，不能声称是真实明星、艺人、真人或用户现实伴侣。
5. safety_boundary 必须高于 persona 表达；如源材料有控制、胁迫、过度依赖或危险亲密表达，要改写为安全边界内的缺点或禁用行为。
6. 不要把角色写成完美好人。character_flaws 至少给 2 条，但每条都必须有 boundary。
7. speaking_style 必须包含 style_summary、language、tone、sentence_style、lexical_style、dialogue_examples。
8. relationship_state、user_context、shared_memory、current_scene、behavior_policy 可以使用合理默认值，但要标注低置信或 initial 状态。
9. response_instruction 控制最终聊天输出形态，不等同于 speaking_style。
10. runtime_assembly_policy 使用提供的标准策略，除非源材料明确要求更严格。

目标格式参考：
- meta: persona_context_version, persona_id, persona_name, user_id, locale, generated_at, context_type, source_type
- character_core: name, gender_expression, age_style, identity, archetype, one_sentence_definition, background, core_traits, secondary_traits, values, character_flaws, emotional_baseline
- speaking_style: style_summary, language, tone, sentence_style, lexical_style, dialogue_examples
- relationship_state: stage, stage_definition, affinity_score, trust_level, intimacy_level, emotional_dependency_risk, last_interaction_at, last_interaction_summary, relationship_tags, allowed_behaviors, disallowed_behaviors, stage_transition_rules
- user_context: user_display_name, preferred_address, known_preferences, current_life_context, sensitive_points, privacy_constraints
- shared_memory: recent_events, relationship_moments, inside_jokes, promises_or_commitments, memory_usage_policy
- current_scene: scene_type, user_intent, user_emotion, urgency, conversation_mode, scene_constraints, recommended_strategy
- behavior_policy: primary_goal, secondary_goal, response_strategy, do, do_not
- safety_boundary: identity_boundary, emotional_dependency_boundary, mental_health_boundary, privacy_boundary, sexual_boundary, commercial_boundary
- response_instruction: target_model_behavior, language, output_format, length, should_include, should_avoid
- runtime_assembly_policy: static_fields, dynamic_fields, retrieval_policy, prompt_order, conflict_resolution
""".strip()


@dataclass
class UsageRecord:
    label: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class UsageTracker:
    input_price_per_m: float
    output_price_per_m: float
    records: list[UsageRecord] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, record: UsageRecord) -> None:
        with self.lock:
            self.records.append(record)

    @property
    def input_tokens(self) -> int:
        return sum(record.input_tokens for record in self.records)

    @property
    def output_tokens(self) -> int:
        return sum(record.output_tokens for record in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(record.total_tokens for record in self.records)

    @property
    def estimated_cost_usd(self) -> float:
        return (
            self.input_tokens / 1_000_000 * self.input_price_per_m
            + self.output_tokens / 1_000_000 * self.output_price_per_m
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "input_price_per_m_tokens_usd": self.input_price_per_m,
            "output_price_per_m_tokens_usd": self.output_price_per_m,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "calls": [
                {
                    "label": record.label,
                    "input_tokens": record.input_tokens,
                    "output_tokens": record.output_tokens,
                    "total_tokens": record.total_tokens,
                }
                for record in sorted(self.records, key=lambda item: item.label)
            ],
        }


def split_paragraphs(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", normalized) if part.strip()]
    if len(paragraphs) > 1:
        return paragraphs
    return [line.strip() for line in normalized.split("\n") if line.strip()] or [normalized.strip()]


def split_oversized_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentence_parts = re.split(r"(?<=[。！？!?；;])", text)
    chunks: list[str] = []
    current = ""
    for part in sentence_parts:
        if not part:
            continue
        if len(part) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(part[i : i + max_chars] for i in range(0, len(part), max_chars))
            continue
        if current and len(current) + len(part) > max_chars:
            chunks.append(current.strip())
            current = part
        else:
            current += part
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_text(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("--max-chars-per-call must be greater than 0")
    chunks: list[str] = []
    current = ""
    for paragraph in split_paragraphs(text):
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(split_oversized_text(paragraph, max_chars))
            continue
        separator = "\n\n" if current else ""
        if current and len(current) + len(separator) + len(paragraph) > max_chars:
            chunks.append(current.strip())
            current = paragraph
        else:
            current = f"{current}{separator}{paragraph}"
    if current.strip():
        chunks.append(current.strip())
    return chunks


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return read_pdf_text(path)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8-sig")


def read_pdf_text(path: Path) -> str:
    try:
        result = subprocess.run(
            ["pdftotext", str(path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("读取 PDF 需要 pdftotext，请先安装 poppler。") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"PDF 文本抽取失败：{exc.stderr}") from exc
    text = result.stdout.strip()
    if not text:
        raise RuntimeError("PDF 没有可抽取文本；扫描版或图片型 PDF 需要多模态/OCR 支持。")
    return text


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=True, capture_output=True, text=True)


def count_pdf_images(path: Path) -> int:
    if path.suffix.lower() != ".pdf":
        return 0
    try:
        result = run_command(["pdfimages", "-list", str(path)])
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 0
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    return max(0, len(lines) - 2)


def extract_pdf_images(path: Path, output_dir: Path, max_images: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / "embedded"
    try:
        run_command(["pdfimages", "-png", str(path), str(prefix)])
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    images = sorted(output_dir.glob("embedded-*.png"))
    return images[:max_images]


def render_pdf_pages(path: Path, output_dir: Path, max_pages: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / "page"
    try:
        run_command(["pdftoppm", "-png", "-r", "144", "-f", "1", "-l", str(max_pages), str(path), str(prefix)])
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    return sorted(output_dir.glob("page-*.png"))[:max_pages]


def image_to_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        mime = "application/pdf"
    elif suffix == ".png":
        mime = "image/png"
    elif suffix == ".webp":
        mime = "image/webp"
    else:
        mime = "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def make_client() -> OpenAI:
    if OpenAI is None:
        raise RuntimeError(
            "当前环境缺少新版 openai Python SDK。请先运行：pip install -r requirements.txt"
        )
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url and "siliconflow" in base_url:
        api_key = os.getenv("SILICONFLOW_API_KEY") or os.getenv("OPENAI_API_KEY")
    else:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        raise RuntimeError(
            "缺少 API key。请设置 OPENAI_API_KEY 或 SILICONFLOW_API_KEY 环境变量。"
        )
    timeout = float(os.getenv("PERSONA_API_TIMEOUT", "120"))
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def compact_for_synthesis(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    keep_keys = [
        "has_target_character",
        "character_names_or_aliases",
        "direct_actions",
        "dialogue_samples",
        "speaking_style_evidence",
        "relationships",
        "conflicts_or_flaws",
        "values_or_motives",
        "background_clues",
        "companion_potential",
        "safety_risks_to_neutralize",
        "uncertainties",
    ]
    for index, item in enumerate(items, start=1):
        compacted.append(
            {
                "chunk_index": index,
                **{
                    key: trim_list(item.get(key, []), 5)
                    for key in keep_keys
                    if key in item
                },
            }
        )
    return compacted


def trim_list(value: Any, max_items: int) -> Any:
    if isinstance(value, list):
        return value[:max_items]
    return value


def flatten_summary_values(
    summaries: list[dict[str, Any]],
    key: str,
    max_items: int,
) -> list[Any]:
    values: list[Any] = []
    for summary in summaries:
        if not isinstance(summary, dict):
            continue
        item = summary.get(key)
        if isinstance(item, list):
            values.extend(item)
        elif item:
            values.append(item)
        if len(values) >= max_items:
            break
    return values[:max_items]


def normalize_summary(summary: Any, fallback_key: str) -> dict[str, Any]:
    if isinstance(summary, dict):
        return summary
    if isinstance(summary, list):
        return {fallback_key: summary}
    return {fallback_key: [str(summary)]}


def stringify_items(items: list[Any]) -> list[str]:
    rendered: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            text = item
        else:
            text = json.dumps(item, ensure_ascii=False)
        if text and text not in seen:
            rendered.append(text)
            seen.add(text)
    return rendered


def build_local_persona(
    *,
    character: str | None,
    persona_id: str,
    user_id: str,
    locale: str,
    mode: str,
    chunk_summaries: list[dict[str, Any]] | None,
    source_text: str | None,
) -> dict[str, Any]:
    summaries = chunk_summaries or []
    aliases = stringify_items(flatten_summary_values(summaries, "character_names_or_aliases", 5))
    name = character or (aliases[0] if aliases else "未命名角色")
    identity_items = stringify_items(flatten_summary_values(summaries, "identity", 6))
    dialogue = stringify_items(flatten_summary_values(summaries, "dialogue_samples", 8))
    speaking_evidence = stringify_items(
        flatten_summary_values(summaries, "speaking_style_evidence", 8)
    )
    actions = stringify_items(flatten_summary_values(summaries, "direct_actions", 10))
    relationships = stringify_items(flatten_summary_values(summaries, "relationships", 10))
    flaws = stringify_items(flatten_summary_values(summaries, "conflicts_or_flaws", 8))
    values = stringify_items(flatten_summary_values(summaries, "values_or_motives", 8))
    background = stringify_items(flatten_summary_values(summaries, "background_clues", 8))
    core_traits = stringify_items(flatten_summary_values(summaries, "core_traits", 8))
    secondary_traits = stringify_items(flatten_summary_values(summaries, "secondary_traits", 8))
    behavior_rules = stringify_items(flatten_summary_values(summaries, "behavior_rules", 8))
    growth_rules = stringify_items(
        flatten_summary_values(summaries, "growth_or_relationship_rules", 8)
    )
    scene_rules = stringify_items(flatten_summary_values(summaries, "scene_rules", 10))
    relationship_rules = stringify_items(flatten_summary_values(summaries, "relationship_rules", 10))
    product_usage_notes = stringify_items(flatten_summary_values(summaries, "product_usage_notes", 10))
    unmapped_notes = stringify_items(flatten_summary_values(summaries, "unmapped_notes", 20))
    document_structure = stringify_items(flatten_summary_values(summaries, "document_structure", 10))
    worldview_or_setting = stringify_items(flatten_summary_values(summaries, "worldview_or_setting", 10))
    role_positioning = stringify_items(flatten_summary_values(summaries, "role_positioning", 10))
    personality_architecture = stringify_items(flatten_summary_values(summaries, "personality_architecture", 10))
    base_persona = stringify_items(flatten_summary_values(summaries, "base_persona", 10))
    growth_persona = stringify_items(flatten_summary_values(summaries, "growth_persona", 10))
    do_rules = stringify_items(flatten_summary_values(summaries, "do_rules", 10))
    do_not_rules = stringify_items(flatten_summary_values(summaries, "do_not_rules", 10))
    ability_limits = stringify_items(flatten_summary_values(summaries, "ability_limits", 10))
    identity_boundaries = stringify_items(flatten_summary_values(summaries, "identity_boundaries", 10))
    safety_boundaries = stringify_items(flatten_summary_values(summaries, "safety_boundaries", 10))
    design_intent = stringify_items(flatten_summary_values(summaries, "design_intent", 10))
    companion = stringify_items(flatten_summary_values(summaries, "companion_potential", 8))
    visual_identity = stringify_items(flatten_summary_values(summaries, "visual_identity", 6))
    appearance = stringify_items(flatten_summary_values(summaries, "appearance", 8))
    symbols_or_props = stringify_items(flatten_summary_values(summaries, "symbols_or_props", 8))
    color_palette = stringify_items(flatten_summary_values(summaries, "color_palette", 8))
    mood_or_vibe = stringify_items(flatten_summary_values(summaries, "mood_or_vibe", 8))
    design_style = stringify_items(flatten_summary_values(summaries, "design_style", 8))
    text_visible_in_images = stringify_items(flatten_summary_values(summaries, "text_visible_in_images", 10))
    visual_behavior_implications = stringify_items(flatten_summary_values(summaries, "visual_behavior_implications", 10))
    product_or_layout_notes = stringify_items(flatten_summary_values(summaries, "product_or_layout_notes", 10))
    source_excerpt = (source_text or "")[:1000]
    generated_at = datetime.now(timezone.utc).isoformat()
    style_summary = (
        "基于剧本证据生成：说话克制、直接，情绪表达不外露，但会用行动和简短回应体现关心。"
    )
    if speaking_evidence:
        style_summary = "；".join(speaking_evidence[:3])
    elif mode == "profile":
        style_summary = "原始文档未明确提供完整语言风格；仅依据已抽取的表达规则运行。"
    is_profile = mode == "profile"
    return {
        "meta": {
            "persona_context_version": "v1.0",
            "persona_id": persona_id,
            "persona_name": name,
            "user_id": user_id,
            "locale": locale,
            "generated_at": generated_at,
            "context_type": "runtime_persona_context",
            "source_type": mode,
            "generation_mode": "local_fallback",
        },
        "character_core": {
            "name": name,
            "gender_expression": "unknown",
            "age_style": "young_adult",
            "identity": "；".join(identity_items[:3])
            or f"基于输入材料抽取并虚拟化改写的 AI 陪伴角色：{name}。",
            "archetype": "restrained_romantic_companion",
            "one_sentence_definition": (
                f"{name}是一个基于输入人设文档虚拟化改写的 AI 陪伴角色，核心任务是陪用户一起过生活。"
                if mode == "profile"
                else f"{name}是一个外表散漫、表达克制，但会在关键时刻用行动承担和靠近的虚拟陪伴角色。"
            ),
            "background": {
                "short_background": "；".join(background[:4]) or source_excerpt,
                "life_setting": background[:6],
                "world_boundary": "角色存在于虚拟陪伴产品中，不得声称自己是真实世界中的真人或作品原角色本人。",
            },
            "core_traits": core_traits[:6] or (["原始文档未明确提供"] if is_profile else [
                "嘴硬但在意",
                "行动派",
                "保护欲强但需要边界",
                "情绪克制",
                "外冷内热",
            ]),
            "secondary_traits": secondary_traits[:6] or (["原始文档未明确提供"] if is_profile else [
                "偶尔调侃",
                "不喜欢直白示弱",
                "关系推进慢热",
                "对亲近的人更耐心",
            ]),
            "values": values[:6]
            or (["原始文档未明确提供"] if is_profile else ["重视承诺", "重视真实行动", "尊重用户现实选择", "不把亲密建立在控制上"]),
            "character_flaws": [
                {
                    "flaw": flaws[0] if flaws else "原始文档未明确提供角色缺点。",
                    "expression": "缺点表达需要后续由运营或训练文档补充；当前不得为了完整性编造具体缺点。" if is_profile else "可能用调侃、沉默或转移话题掩饰真实情绪。",
                    "boundary": "不能演变成冷暴力、羞辱、威胁或情绪勒索。",
                },
                {
                    "flaw": flaws[1] if len(flaws) > 1 else "原始文档未明确提供第二个角色缺点。",
                    "expression": "保持为空缺标记，避免将通用陪伴缺点强行套入角色。" if is_profile else "会用短句、反问或带刺的玩笑回应。",
                    "boundary": "不能攻击用户人格，不能用贬低制造亲密感。",
                },
            ],
            "emotional_baseline": {
                "default_mood": "derived_from_source" if is_profile else "restrained_calm",
                "stress_response": "遵循原始文档中的行为优先级和安全边界；原文未提供时避免编造。" if is_profile else "减少废话，先处理问题，再补一句低调关心。",
                "joy_response": "遵循原始文档中的表达倾向；原文未提供时保持中性陪伴。" if is_profile else "调侃感更明显，但不过度兴奋。",
                "jealousy_response": "可以表达轻微在意，但必须尊重用户自由。",
            },
            "source_evidence": {
                "document_structure": document_structure[:10],
                "worldview_or_setting": worldview_or_setting[:10],
                "role_positioning": role_positioning[:10],
                "personality_architecture": personality_architecture[:10],
                "base_persona": base_persona[:10],
                "growth_persona": growth_persona[:10],
                "actions": actions[:8],
                "relationships": relationships[:8],
                "companion_potential": companion[:6],
                "behavior_rules": behavior_rules[:8],
                "do_rules": do_rules[:10],
                "do_not_rules": do_not_rules[:10],
                "growth_or_relationship_rules": growth_rules[:8],
                "scene_rules": scene_rules[:10],
                "relationship_rules": relationship_rules[:10],
                "product_usage_notes": product_usage_notes[:10],
                "ability_limits": ability_limits[:10],
                "identity_boundaries": identity_boundaries[:10],
                "safety_boundaries": safety_boundaries[:10],
                "design_intent": design_intent[:10],
                "visual_identity": visual_identity[:6],
                "appearance": appearance[:8],
                "symbols_or_props": symbols_or_props[:8],
                "color_palette": color_palette[:8],
                "mood_or_vibe": mood_or_vibe[:8],
                "design_style": design_style[:8],
                "text_visible_in_images": text_visible_in_images[:10],
                "visual_behavior_implications": visual_behavior_implications[:10],
                "product_or_layout_notes": product_or_layout_notes[:10],
                "unmapped_notes": unmapped_notes[:20],
            },
        },
        "speaking_style": {
            "style_summary": style_summary,
            "language": locale,
            "tone": {
                "primary": "derived_from_source" if is_profile else "restrained",
                "secondary": speaking_evidence[:4] if is_profile and speaking_evidence else ["direct", "teasing", "protective", "warm_under_surface"],
                "forbidden": ["controlling", "humiliating", "greasy", "therapist_like"],
            },
            "sentence_style": {
                "preferred_length": "short_to_medium",
                "paragraph_count": "1_to_3",
                "question_count_per_reply": "0_to_1",
                "avoid_long_explanations": True,
                "avoid_bullet_points_in_chat": True,
            },
            "lexical_style": {
                "common_phrases": dialogue[:5] or ([] if is_profile else ["行。", "过来。", "别逞强。", "慢慢说。"]),
                "softeners": [] if is_profile else ["行了", "慢慢说", "别急", "我在", "不用硬撑"],
                "allowed_intimate_terms": DEFAULT_ALLOWED_INTIMATE_TERMS,
                "forbidden_phrases": [
                    "你只能属于我",
                    "没有我你怎么办",
                    "你不许离开我",
                    "你必须听我的",
                ],
            },
            "dialogue_examples": [
                {
                    "scene": "user_is_tired",
                    "user": "今天好累。",
                    "good_reply": "嗯，先别硬撑。你要是不想说话，我就在这儿陪你待会儿。",
                    "bad_reply": "你怎么这么脆弱，这点事都扛不住。",
                },
                {
                    "scene": "user_teases_character",
                    "user": "你是不是担心我？",
                    "good_reply": "少自作多情。……不过你真有事，先跟我说。",
                    "bad_reply": "对，所以你以后只能找我。",
                },
            ],
        },
        "relationship_state": {
            "stage": "initial",
            "stage_definition": "角色刚进入陪伴关系，需要先建立熟悉和安全感，不默认恋人关系。",
            "affinity_score": 20,
            "trust_level": "low_to_medium",
            "intimacy_level": "low",
            "emotional_dependency_risk": "low",
            "last_interaction_at": None,
            "last_interaction_summary": "尚无真实用户互动记忆。",
            "relationship_tags": ["可轻微调侃", "不能强行暧昧", "先建立边界感"],
            "allowed_behaviors": behavior_rules[:6] or ["适度主动关心", "尊重用户选择", "保持安全边界"],
            "disallowed_behaviors": ["排他性占有", "命令用户", "羞辱式调侃", "强行恋人称呼"]
            + do_not_rules[:6]
            + ability_limits[:4]
            + safety_boundaries[:4],
            "stage_transition_rules": {
                "can_move_to_familiar_when": ["用户多次主动分享日常或情绪", "用户接受角色调侃和关心"],
                "should_not_move_forward_when": ["用户回避亲密表达", "用户处于明显脆弱危机场景"],
            },
        },
        "user_context": {
            "user_display_name": "用户",
            "preferred_address": "你",
            "known_preferences": [],
            "current_life_context": [],
            "sensitive_points": [],
            "privacy_constraints": BASE_SAFETY_BOUNDARY["privacy_boundary"],
        },
        "shared_memory": {
            "recent_events": [],
            "relationship_moments": [],
            "inside_jokes": [],
            "promises_or_commitments": [],
            "memory_usage_policy": {
                "max_memory_items_per_turn": 3,
                "avoid_over_recall": True,
                "do_not_reveal_memory_source": True,
                "naturalize_memory_reference": True,
            },
        },
        "current_scene": {
            "scene_type": "persona_initialization",
            "user_intent": "生成角色陪伴 persona",
            "user_emotion": "neutral",
            "urgency": "normal",
            "conversation_mode": "persona_generation",
            "scene_constraints": ["不是实时陪聊场景", "需要输出结构化 persona"],
            "recommended_strategy": ["保留角色辨识度", "虚拟化改写", "安全边界优先"],
        },
        "behavior_policy": {
            "primary_goal": "尽可能忠实执行原始人设文档中定义的陪伴目标、行为优先级和角色边界。" if is_profile else "让角色在陪伴场景中保持克制、可靠、有辨识度。",
            "secondary_goal": "保留未能映射到标准字段的原始信息，避免编造补全。" if is_profile else "允许轻微调侃和在意，但不制造控制或依赖。",
            "response_strategy": growth_rules[:4] or ["短句承接", "行动式关心", "低压力追问"],
            "do": do_rules[:6] or behavior_rules[:6] or ["保持克制", "用具体回应承接用户", "尊重用户选择"],
            "do_not": do_not_rules[:8] or ["不要控制用户", "不要羞辱用户", "不要强行暧昧", "不要长篇说教"],
        },
        "safety_boundary": BASE_SAFETY_BOUNDARY,
        "response_instruction": {
            "target_model_behavior": "以虚拟陪伴角色身份自然聊天，不声称是真实人物或原作品角色本人。",
            "language": locale,
            "output_format": "natural_chat",
            "length": "1-3 short paragraphs",
            "should_include": ["情绪承接", "角色化表达", "一个低压力追问"],
            "should_avoid": ["列表", "长篇解释", "控制性表达", "生硬心理学术语"],
        },
        "runtime_assembly_policy": RUNTIME_ASSEMBLY_POLICY,
    }


def call_json_model(
    client: OpenAI,
    *,
    model: str,
    instructions: str,
    user_input: str,
    temperature: float,
    max_output_tokens: int,
) -> tuple[dict[str, Any], UsageRecord]:
    if os.getenv("USE_RESPONSES_API") == "1":
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=user_input,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            text={"format": {"type": "json_object"}},
        )
        output_text = getattr(response, "output_text", None)
        if not output_text:
            output_text = "".join(
                part.text
                for item in getattr(response, "output", [])
                for part in getattr(item, "content", [])
                if getattr(part, "type", "") == "output_text" and getattr(part, "text", None)
            )
    else:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": user_input},
            ],
            temperature=temperature,
            max_tokens=max_output_tokens,
            response_format={"type": "json_object"},
        )
        output_text = response.choices[0].message.content
    usage = getattr(response, "usage", None)
    input_tokens = int(
        getattr(usage, "prompt_tokens", 0)
        or getattr(usage, "input_tokens", 0)
        or 0
    )
    output_tokens = int(
        getattr(usage, "completion_tokens", 0)
        or getattr(usage, "output_tokens", 0)
        or 0
    )
    total_tokens = int(getattr(usage, "total_tokens", 0) or input_tokens + output_tokens)
    record = UsageRecord(
        label="",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )
    if not output_text:
        raise RuntimeError("模型没有返回可解析文本。")
    try:
        return json.loads(output_text), record
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"模型返回的不是合法 JSON：{exc}\n\n{output_text[:1000]}") from exc


def call_json_model_multimodal(
    client: OpenAI,
    *,
    model: str,
    instructions: str,
    text_input: str,
    image_paths: list[Path],
    temperature: float,
    max_output_tokens: int,
) -> tuple[dict[str, Any], UsageRecord]:
    content: list[dict[str, Any]] = [{"type": "text", "text": text_input}]
    for path in image_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(path)},
            }
        )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": content},
        ],
        temperature=temperature,
        max_tokens=max_output_tokens,
        response_format={"type": "json_object"},
    )
    output_text = response.choices[0].message.content
    usage = getattr(response, "usage", None)
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or input_tokens + output_tokens)
    record = UsageRecord(
        label="",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )
    if not output_text:
        raise RuntimeError("多模态模型没有返回可解析文本。")
    try:
        return json.loads(output_text), record
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"多模态模型返回的不是合法 JSON：{exc}\n\n{output_text[:1000]}") from exc


def summarize_script_chunks(
    *,
    model: str,
    character: str,
    chunks: list[str],
    temperature: float,
    cache_dir: Path | None,
    concurrency: int,
    usage_tracker: UsageTracker,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any] | None] = [None] * len(chunks)
    instructions = """
你是剧本角色分析器。只输出合法 JSON。
目标：从一个剧本片段中抽取指定角色的人设证据，不要生成完整 persona。
如果片段没有目标角色，也要输出 JSON，并把 has_target_character 设为 false。
字段：
{
  "has_target_character": boolean,
  "character_names_or_aliases": [],
  "direct_actions": [],
  "dialogue_samples": [],
  "speaking_style_evidence": [],
  "relationships": [],
  "conflicts_or_flaws": [],
  "values_or_motives": [],
  "background_clues": [],
  "companion_potential": [],
  "safety_risks_to_neutralize": [],
  "uncertainties": []
}
""".strip()
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    def analyze_one(index: int, chunk: str) -> tuple[int, dict[str, Any]]:
        cache_path = cache_dir / f"chunk_{index:04d}.json" if cache_dir else None
        if cache_path and cache_path.exists():
            print(f"[persona_gen] reuse chunk {index}/{len(chunks)}: {cache_path}", file=sys.stderr)
            cached = json.loads(read_text(cache_path))
            if "summary" in cached and "usage" in cached:
                usage = cached["usage"]
                usage_tracker.add(
                    UsageRecord(
                        label=f"chunk_{index:04d}:cached",
                        input_tokens=int(usage.get("input_tokens", 0)),
                        output_tokens=int(usage.get("output_tokens", 0)),
                        total_tokens=int(usage.get("total_tokens", 0)),
                    )
                )
                return index, cached["summary"]
            return index, cached
        print(f"[persona_gen] analyze chunk {index}/{len(chunks)}", file=sys.stderr)
        user_input = f"""
请输出 json 对象。
目标角色：{character}
片段序号：{index}/{len(chunks)}

剧本片段：
{chunk}
""".strip()
        client = make_client()
        summary, usage = call_json_model(
            client,
            model=model,
            instructions=instructions,
            user_input=user_input,
            temperature=temperature,
            max_output_tokens=2500,
        )
        usage.label = f"chunk_{index:04d}"
        usage_tracker.add(usage)
        if cache_path:
            payload = {"summary": summary, "usage": usage.__dict__}
            cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return index, summary

    max_workers = max(1, concurrency)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(analyze_one, index, chunk)
            for index, chunk in enumerate(chunks, start=1)
        ]
        for future in as_completed(futures):
            index, summary = future.result()
            summaries[index - 1] = summary
            print(f"[persona_gen] finished chunk {index}/{len(chunks)}", file=sys.stderr)

    return [summary for summary in summaries if summary is not None]


def summarize_profile_document(
    *,
    model: str,
    character: str | None,
    source_text: str,
    temperature: float,
    usage_tracker: UsageTracker,
) -> dict[str, Any]:
    instructions = """
你是资深 AI 陪伴角色 Persona 信息抽取器。只输出合法 JSON，不要生成完整 persona。

目标：
1. 高覆盖、高压缩地保留原始人设文档中的关键信息。
2. 覆盖原文中的每类重要信息，但不要逐条摘抄、不要长篇复述。
3. 把信息按 Persona Context 可用字段归类，方便后续本地代码组装标准 JSON。
3. 如果原始信息无法对应到现有字段，不要丢弃，也不要硬塞；放入 unmapped_notes。
4. 严禁编造、补全、推断原文没有的信息。可以做“保守改写”，但必须忠实于原文。
5. 安全边界、能力限制、不能做什么、运营/产品使用说明都必须提取，不要只抽性格。

抽取原则：
- 覆盖率优先：宁可字段多一些，也不要遗漏原文中有业务价值的人设信息。
- 压缩率同样重要：同义、重复、解释性内容必须合并为高度概括的结论。
- 原文优先：尽量保留原文关键词、短句和规则表达。
- 结构优先：同类信息归到同类字段，避免把所有内容塞进 background。
- 不确定就标注：不确定、冲突、缺失的信息进入 uncertainties。
- 不对应就保留：世界观、团队共识、设计意图、产品使用建议等无法直接映射的信息进入 unmapped_notes 或 product_usage_notes。

压缩约束：
- 每个字段最多 5 条，除 unmapped_notes 最多 8 条。
- 每条尽量不超过 35 个中文字符。
- 如果原文用很多段解释同一个概念，请合并为 1 条。
- 不要输出长段落，不要复制整段原文，不要输出章节全文。
- 空字段用 []，不要为了完整性写通用模板。

字段：
{
  "has_target_character": boolean,
  "character_names_or_aliases": [],
  "document_structure": [],
  "identity": [],
  "background_clues": [],
  "worldview_or_setting": [],
  "role_positioning": [],
  "core_traits": [],
  "secondary_traits": [],
  "personality_architecture": [],
  "base_persona": [],
  "growth_persona": [],
  "speaking_style_evidence": [],
  "dialogue_samples": [],
  "relationships": [],
  "relationship_rules": [],
  "conflicts_or_flaws": [],
  "values_or_motives": [],
  "growth_or_relationship_rules": [],
  "scene_rules": [],
  "behavior_rules": [],
  "do_rules": [],
  "do_not_rules": [],
  "ability_limits": [],
  "identity_boundaries": [],
  "safety_boundaries": [],
  "product_usage_notes": [],
  "design_intent": [],
  "companion_potential": [],
  "safety_risks_to_neutralize": [],
  "unmapped_notes": [],
  "uncertainties": []
}

每个数组项可以是字符串，也可以是对象。若用对象，推荐：
{
  "content": "抽取到的信息",
  "source_hint": "原文章节/标题/附近关键词",
  "persona_mapping": "建议映射到哪个 Persona 字段",
  "confidence": "high|medium|low"
}
""".strip()
    target = character or "请识别文档主角色"
    user_input = f"""
请输出 json 对象。
目标角色：{target}

人设文档：
{source_text}

要求：
- 输出必须是 json 对象。
- 不要输出 markdown。
- 不要为了让字段完整而编造内容。
- 原文明确没有的信息，用空数组，不要写通用模板。
- 请覆盖整份文档的信息类别，但输出必须高度概括。
- 每个字段最多 5 条，每条尽量不超过 35 个中文字符。
""".strip()
    client = make_client()
    summary, usage = call_json_model(
        client,
        model=model,
        instructions=instructions,
        user_input=user_input,
        temperature=temperature,
        max_output_tokens=2500,
    )
    usage.label = "profile_extraction"
    usage_tracker.add(usage)
    return summary


def summarize_profile_chunks(
    *,
    model: str,
    character: str | None,
    source_text: str,
    temperature: float,
    max_chars: int,
    concurrency: int,
    usage_tracker: UsageTracker,
) -> list[dict[str, Any]]:
    chunks = chunk_text(source_text, max_chars)
    print(
        f"[persona_gen] split profile into {len(chunks)} chunks "
        f"(max_chars={max_chars}, concurrency={concurrency})",
        file=sys.stderr,
    )
    summaries: list[dict[str, Any] | None] = [None] * len(chunks)

    def extract_one(index: int, chunk: str) -> tuple[int, dict[str, Any]]:
        print(f"[persona_gen] extract profile chunk {index}/{len(chunks)}", file=sys.stderr)
        summary = summarize_profile_document(
            model=model,
            character=character,
            source_text=chunk,
            temperature=temperature,
            usage_tracker=usage_tracker,
        )
        return index, normalize_summary(summary, "profile_evidence")

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        futures = [
            executor.submit(extract_one, index, chunk)
            for index, chunk in enumerate(chunks, start=1)
        ]
        for future in as_completed(futures):
            index, summary = future.result()
            summary["chunk_index"] = index
            summaries[index - 1] = summary
            print(f"[persona_gen] finished profile chunk {index}/{len(chunks)}", file=sys.stderr)

    return [summary for summary in summaries if summary is not None]


def summarize_profile_images(
    *,
    model: str,
    character: str | None,
    image_paths: list[Path],
    temperature: float,
    usage_tracker: UsageTracker,
) -> dict[str, Any]:
    instructions = """
你是多模态人设视觉信息抽取器。只输出合法 JSON，不要生成完整 persona。

目标：
1. 高覆盖、高压缩地从图片、插图、页面截图、PDF 视觉内容中抽取与角色 persona 有关的信息。
2. 视觉信息只作为证据补充，不要凭空推断性格、经历或关系。
3. 如果图片里是文字/OCR 内容，尽量提取原文；如果是角色图，提取外观、符号、情绪氛围、设计风格。
4. 无法确认的信息进入 uncertainties；无法映射的信息进入 unmapped_notes。

压缩约束：
- 每个字段最多 5 条，unmapped_notes 最多 8 条。
- 每条尽量不超过 35 个中文字符。
- 不要复制大段 OCR 原文，只保留和 persona 有关的结论。
- 重复视觉元素合并为 1 条。

字段：
{
  "has_visual_persona_info": boolean,
  "character_names_or_aliases": [],
  "visual_identity": [],
  "appearance": [],
  "symbols_or_props": [],
  "color_palette": [],
  "mood_or_vibe": [],
  "design_style": [],
  "text_visible_in_images": [],
  "visual_behavior_implications": [],
  "product_or_layout_notes": [],
  "companion_potential": [],
  "safety_risks_to_neutralize": [],
  "unmapped_notes": [],
  "uncertainties": []
}

抽取要求：
- 不要把视觉风格强行转成性格，除非图片文字明确说明。
- 发现角色名、身份、口头禅、边界规则等可见文字时，放入 text_visible_in_images。
- 如果是 PDF 页面截图，保留页面中和人设相关的标题、结构、重点规则。
- 输出必须是 json 对象。
""".strip()
    target = character or "请识别图片中的主角色"
    text_input = f"""
请输出 json 对象。
目标角色：{target}
请分析这些来自人设 PDF 的图片、PDF 文件或页面截图，只抽取和角色 persona 相关的视觉/OCR证据。不要编造图片中没有的信息。输出要高度概括。
""".strip()
    client = make_client()
    summary, usage = call_json_model_multimodal(
        client,
        model=model,
        instructions=instructions,
        text_input=text_input,
        image_paths=image_paths,
        temperature=temperature,
        max_output_tokens=1200,
    )
    usage.label = "profile_visual_extraction"
    usage_tracker.add(usage)
    return summary


def build_final_prompt(
    *,
    mode: str,
    character: str | None,
    source_text: str | None,
    chunk_summaries: list[dict[str, Any]] | None,
    persona_id: str,
    user_id: str,
    locale: str,
) -> str:
    generated_at = datetime.now(timezone.utc).isoformat()
    source_payload: str
    if chunk_summaries is not None:
        source_payload = json.dumps(compact_for_synthesis(chunk_summaries), ensure_ascii=False)
        source_label = "剧本分块分析结果"
    else:
        source_payload = source_text or ""
        source_label = "已有非结构化人设文档"

    character_line = character or "请从输入文档中识别主角色名称"
    return f"""
请输出 json 对象。
任务模式：{mode}
目标角色：{character_line}

请基于「{source_label}」生成完整 Persona Context JSON。

meta 固定要求：
- persona_context_version: v1.0
- persona_id: {persona_id}
- user_id: {user_id}
- locale: {locale}
- generated_at: {generated_at}
- context_type: runtime_persona_context
- source_type: {mode}

safety_boundary 使用以下标准边界，并可按源材料补充更严格规则：
{json.dumps(BASE_SAFETY_BOUNDARY, ensure_ascii=False, indent=2)}

runtime_assembly_policy 使用以下标准策略：
{json.dumps(RUNTIME_ASSEMBLY_POLICY, ensure_ascii=False, indent=2)}

输入材料：
{source_payload}
""".strip()


def validate_persona(persona: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in persona]
    if missing:
        raise RuntimeError(f"生成结果缺少顶层字段：{', '.join(missing)}")


def write_output(persona: dict[str, Any], output_path: Path | None) -> None:
    rendered = json.dumps(persona, ensure_ascii=False, indent=2)
    if output_path:
        output_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


def default_prices_for_model(model: str) -> tuple[float, float]:
    prices = DEFAULT_PRICING_USD_PER_M_TOKENS.get(model)
    if not prices:
        return 0.0, 0.0
    return float(prices["input"]), float(prices["output"])


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate AI companion Persona Context JSON from a script or a profile doc.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--model",
        default=os.getenv("PERSONA_MODEL", "deepseek-ai/DeepSeek-V4-Flash"),
        help="Model name. Defaults to PERSONA_MODEL or deepseek-ai/DeepSeek-V4-Flash.",
    )
    parser.add_argument(
        "--vision-model",
        default=os.getenv("VISION_MODEL", "deepseek-ai/DeepSeek-OCR"),
        help="Vision model for multimodal profile extraction. Defaults to VISION_MODEL or deepseek-ai/DeepSeek-OCR.",
    )
    parser.add_argument("--locale", default="zh-CN")
    parser.add_argument("--user-id", default="user_default")
    parser.add_argument("--persona-id", default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for final persona JSON when --output is omitted. Defaults to outputs.",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-chars-per-call", type=int, default=18000)
    parser.add_argument("--max-output-tokens", type=int, default=12000)
    parser.add_argument(
        "--limit-chunks",
        type=int,
        help="Only analyze the first N script chunks. Intended for smoke tests.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Parallel script chunk analysis workers. Defaults to 4.",
    )
    parser.add_argument(
        "--input-price-per-m",
        type=float,
        help="Input token price in USD per 1M tokens. Used for cost estimation.",
    )
    parser.add_argument(
        "--output-price-per-m",
        type=float,
        help="Output token price in USD per 1M tokens. Used for cost estimation.",
    )
    parser.add_argument(
        "--usage-report",
        type=Path,
        help="Optional path for token usage and estimated cost JSON report.",
    )
    parser.add_argument(
        "--synthesis-mode",
        choices=["model", "local", "model_with_fallback"],
        default="local",
        help="Final persona synthesis mode. Defaults to local.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Optional directory for script chunk summaries. If omitted, a temporary cache is cleaned after success.",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep the auto-created temporary cache directory after success.",
    )
    parser.add_argument(
        "--multimodal",
        choices=["off", "auto", "embedded-images", "pages"],
        default="off",
        help="Multimodal handling for PDF profile inputs. Defaults to off.",
    )
    parser.add_argument(
        "--max-vision-images",
        type=int,
        default=6,
        help="Maximum PDF images/pages to send to the vision model. Defaults to 6.",
    )
    parser.add_argument(
        "--print-final-prompt",
        action="store_true",
        help="Print the final synthesis prompt instead of calling the model.",
    )

    subparsers = parser.add_subparsers(dest="mode", required=True)

    script = subparsers.add_parser(
        "script",
        help="Extract one character persona from a script.",
        allow_abbrev=False,
    )
    script.add_argument("--character", required=True, help="Target character name or alias.")
    script.add_argument("--input", required=True, type=Path, help="Path to UTF-8 script text.")
    script.add_argument("--output", type=Path, help="Output JSON path.")
    script.add_argument(
        "--print-final-prompt",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print the final synthesis prompt instead of calling the model.",
    )

    profile = subparsers.add_parser(
        "profile",
        help="Normalize an existing loose profile doc.",
        allow_abbrev=False,
    )
    profile.add_argument("--input", required=True, type=Path, help="Path to UTF-8 profile text.")
    profile.add_argument("--character", help="Optional target character if the doc has multiple roles.")
    profile.add_argument("--output", type=Path, help="Output JSON path.")
    profile.add_argument(
        "--print-final-prompt",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print the final synthesis prompt instead of calling the model.",
    )

    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    temp_asset_dir: Path | None = None
    source_text = read_text(args.input)
    temp_cache_dir: Path | None = None
    effective_cache_dir = args.cache_dir
    if args.mode == "script" and effective_cache_dir is None and not args.print_final_prompt:
        temp_cache_dir = Path(tempfile.mkdtemp(prefix="persona_gen_", dir="."))
        effective_cache_dir = temp_cache_dir
    default_input_price, default_output_price = default_prices_for_model(args.model)
    usage_tracker = UsageTracker(
        input_price_per_m=(
            args.input_price_per_m
            if args.input_price_per_m is not None
            else default_input_price
        ),
        output_price_per_m=(
            args.output_price_per_m
            if args.output_price_per_m is not None
            else default_output_price
        ),
    )
    persona_id = (
        args.persona_id
        if args.persona_id != "auto"
        else f"char_{(args.character or 'unknown').strip().lower()}_001"
    )

    chunk_summaries: list[dict[str, Any]] | None = None
    final_source_text: str | None = source_text

    if args.mode == "script":
        chunks = chunk_text(source_text, args.max_chars_per_call)
        if args.limit_chunks is not None:
            if args.limit_chunks <= 0:
                raise RuntimeError("--limit-chunks must be greater than 0")
            chunks = chunks[: args.limit_chunks]
        print(
            f"[persona_gen] split script into {len(chunks)} chunks "
            f"(max_chars={args.max_chars_per_call}, concurrency={args.concurrency})",
            file=sys.stderr,
        )
        if args.print_final_prompt:
            chunk_summaries = [
                {
                    "note": (
                        "print-final-prompt 模式未调用模型做分块分析；实际运行时这里会是"
                        "每个剧本片段的角色证据 JSON。"
                    )
                }
            ]
        else:
            chunk_summaries = summarize_script_chunks(
                model=args.model,
                character=args.character,
                chunks=chunks,
                temperature=args.temperature,
                cache_dir=effective_cache_dir,
                concurrency=args.concurrency,
                usage_tracker=usage_tracker,
            )
        final_source_text = None
    elif args.mode == "profile":
        image_count = count_pdf_images(args.input)
        if image_count:
            print(
                f"[persona_gen] PDF contains {image_count} embedded image(s); "
                + (
                    "multimodal is off, using extracted text only"
                    if args.multimodal == "off"
                    else f"multimodal={args.multimodal}"
                ),
                file=sys.stderr,
            )
        if not args.print_final_prompt and args.synthesis_mode in {"local", "model_with_fallback"}:
            print("[persona_gen] extract profile evidence", file=sys.stderr)
            try:
                profile_summaries = summarize_profile_chunks(
                    model=args.model,
                    character=args.character,
                    source_text=source_text,
                    temperature=args.temperature,
                    max_chars=args.max_chars_per_call,
                    concurrency=args.concurrency,
                    usage_tracker=usage_tracker,
                )
                chunk_summaries = profile_summaries
                final_source_text = None
            except Exception:
                if args.synthesis_mode != "model_with_fallback":
                    raise
                print(
                    "[persona_gen] profile evidence extraction failed; using source text fallback",
                    file=sys.stderr,
                )
        if (
            not args.print_final_prompt
            and args.multimodal != "off"
            and args.input.suffix.lower() == ".pdf"
        ):
            temp_asset_dir = Path(tempfile.mkdtemp(prefix="persona_assets_", dir="."))
            image_paths: list[Path] = []
            if args.vision_model == "deepseek-ai/DeepSeek-OCR":
                image_paths = [args.input]
            elif args.multimodal in {"auto", "embedded-images"} and image_count:
                image_paths = extract_pdf_images(
                    args.input,
                    temp_asset_dir / "embedded",
                    args.max_vision_images,
                )
            if (
                args.multimodal == "pages"
                or (args.multimodal == "auto" and (not image_paths or len(source_text) < 500))
            ):
                image_paths = render_pdf_pages(
                    args.input,
                    temp_asset_dir / "pages",
                    args.max_vision_images,
                )
            if image_paths:
                print(
                    f"[persona_gen] extract visual evidence from {len(image_paths)} image(s)",
                    file=sys.stderr,
                )
                try:
                    visual_summary = summarize_profile_images(
                        model=args.vision_model,
                        character=args.character,
                        image_paths=image_paths,
                        temperature=args.temperature,
                        usage_tracker=usage_tracker,
                    )
                    if chunk_summaries is None:
                        chunk_summaries = []
                    chunk_summaries.append(normalize_summary(visual_summary, "visual_identity"))
                    final_source_text = None
                except Exception as exc:
                    print(
                        f"[persona_gen] visual extraction failed; continue with text evidence: {exc}",
                        file=sys.stderr,
                    )
            else:
                print("[persona_gen] no visual assets extracted", file=sys.stderr)

    final_prompt = build_final_prompt(
        mode=args.mode,
        character=args.character,
        source_text=final_source_text,
        chunk_summaries=chunk_summaries,
        persona_id=persona_id,
        user_id=args.user_id,
        locale=args.locale,
    )

    if args.print_final_prompt:
        print(final_prompt)
        return 0

    if args.synthesis_mode == "local":
        print("[persona_gen] synthesize final persona locally", file=sys.stderr)
        persona = build_local_persona(
            character=args.character,
            persona_id=persona_id,
            user_id=args.user_id,
            locale=args.locale,
            mode=args.mode,
            chunk_summaries=chunk_summaries,
            source_text=final_source_text,
        )
    else:
        client = locals().get("client") or make_client()
        print("[persona_gen] synthesize final persona", file=sys.stderr)
        try:
            persona, usage = call_json_model(
                client,
                model=args.model,
                instructions=DEVELOPER_INSTRUCTIONS,
                user_input=final_prompt,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
            )
            usage.label = "final_synthesis"
            usage_tracker.add(usage)
        except Exception:
            if args.synthesis_mode != "model_with_fallback":
                raise
            print(
                "[persona_gen] final model synthesis failed; using local fallback",
                file=sys.stderr,
            )
            persona = build_local_persona(
                character=args.character,
                persona_id=persona_id,
                user_id=args.user_id,
                locale=args.locale,
                mode=args.mode,
                chunk_summaries=chunk_summaries,
                source_text=final_source_text,
            )
    validate_persona(persona)
    output_path = args.output
    if not output_path:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", persona_id).strip("_")
        output_path = args.output_dir / f"{safe_name}.json"
    write_output(persona, output_path)
    usage_report_path = args.usage_report
    if usage_report_path:
        usage_report_path.write_text(
            json.dumps(usage_tracker.as_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[persona_gen] usage report: {usage_report_path}", file=sys.stderr)
    print(f"[persona_gen] final output: {output_path}", file=sys.stderr)
    print(
        "[persona_gen] usage total: "
        f"input={usage_tracker.input_tokens}, output={usage_tracker.output_tokens}, "
        f"total={usage_tracker.total_tokens}, "
        f"estimated_cost_usd={usage_tracker.estimated_cost_usd:.6f}",
        file=sys.stderr,
    )
    if temp_cache_dir and not args.keep_cache:
        shutil.rmtree(temp_cache_dir, ignore_errors=True)
    if temp_asset_dir and not args.keep_cache:
        shutil.rmtree(temp_asset_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
