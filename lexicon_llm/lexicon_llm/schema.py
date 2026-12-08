"""Đọc schema.yaml và dựng prompt + JSON schema zero-shot cho từng ngôn ngữ (vi, en...)."""
from __future__ import annotations

from pathlib import Path

import yaml


class Schema:
    def __init__(self, path):
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.item_slots: dict[str, dict] = d["item_slots"]
        self.colors: dict[str, str] = d["colors"]
        self.sleeves: dict[str, str] = d["sleeves"]
        self.confusable: dict[str, list[list[str]]] = d.get("confusable", {})
        self.languages: dict[str, dict] = d["languages"]

    def language_config(self, lang: str) -> dict:
        if lang not in self.languages:
            available = ", ".join(sorted(self.languages))
            raise ValueError(f"Ngôn ngữ '{lang}' chưa được khai báo trong schema.yaml (có sẵn: {available})")
        return self.languages[lang]

    def items_task(self, lang: str) -> tuple[str, str, dict]:
        """Tác vụ 1: sinh từ điển món đồ (canonical + synonyms), từ chung mơ hồ, và phụ kiện."""
        lang_cfg = self.language_config(lang)
        lang_name = lang_cfg["display_name"]
        system = (
            f"You are a linguist building a clean, practical {lang_name} person-search clothing lexicon.\n"
            "Rules:\n"
            "- All output phrases must be natural lowercase phrases in the target language.\n"
            "- For each group, put 1-3 of the most common everyday phrases in `canonical` (used for replacement) "
            "and additional common synonyms/variants in `synonyms` (used for recognition only).\n"
            "- Put generic ambiguous clothing nouns (that do not specify the exact subtype) in `ambiguous`.\n"
            "- Put common wearable/carried accessories (glasses, mask, scarf, belt, watch, umbrella) in `accessories`.\n"
            "- Avoid rare, poetic, or overly long phrases."
        )
        lines = [f"Target language: {lang_name} ({lang})", "", "Item slots and groups:"]
        for slot, info in self.item_slots.items():
            if not info["groups"]:
                continue
            lines.append(f"- {slot} ({info['description']}):")
            for group, desc in info["groups"].items():
                lines.append(f"    {group}: {desc}")
        user = "\n".join(lines)

        editable_slots = [s for s, info in self.item_slots.items() if info["groups"]]
        all_groups = [g for s in editable_slots for g in self.item_slots[s]["groups"]]
        group_entry = {
            "type": "object",
            "additionalProperties": False,
            "required": ["slot", "group", "canonical", "synonyms"],
            "properties": {
                "slot": {"type": "string", "enum": editable_slots},
                "group": {"type": "string", "enum": all_groups},
                "canonical": {"type": "array", "items": {"type": "string"}},
                "synonyms": {"type": "array", "items": {"type": "string"}},
            },
        }
        amb_entry = {
            "type": "object",
            "additionalProperties": False,
            "required": ["slot", "phrases"],
            "properties": {
                "slot": {"type": "string", "enum": editable_slots},
                "phrases": {"type": "array", "items": {"type": "string"}},
            },
        }
        js = {
            "type": "object",
            "additionalProperties": False,
            "required": ["groups", "ambiguous", "accessories"],
            "properties": {
                "groups": {"type": "array", "items": group_entry},
                "ambiguous": {"type": "array", "items": amb_entry},
                "accessories": {"type": "array", "items": {"type": "string"}},
            },
        }
        return system, user, js

    def colors_task(self, lang: str) -> tuple[str, str, dict]:
        """Tác vụ 2: sinh từ điển màu sắc (canonical, synonyms, cần chữ 'màu', và màu mơ hồ)."""
        lang_cfg = self.language_config(lang)
        lang_name = lang_cfg["display_name"]
        markers = lang_cfg.get("color_markers", [])
        marker_note = (
            f"- Put words that are only colors when preceded by a color marker ({', '.join(markers)}) in `requires_color_word`.\n"
            if markers
            else "- Leave `requires_color_word` empty for this language.\n"
        )
        system = (
            f"You are a linguist building a clean, practical {lang_name} clothing color lexicon.\n"
            "Rules:\n"
            "- All output phrases must be natural lowercase color phrases in the target language (do not include the word 'color'/'màu').\n"
            "- For each color group, put 1-2 of the most common everyday color terms in `canonical` (used for replacement) "
            "and additional common shade/synonym terms in `synonyms` (recognition only).\n"
            + marker_note
            + "- Put ambiguous color terms (unclear hue, multicolored, dark/light-colored) in `ambiguous`."
        )
        lines = [f"Target language: {lang_name} ({lang})", "", "Color groups:"]
        for group, desc in self.colors.items():
            lines.append(f"- {group}: {desc}")
        user = "\n".join(lines)

        color_entry = {
            "type": "object",
            "additionalProperties": False,
            "required": ["group", "canonical", "synonyms", "requires_color_word"],
            "properties": {
                "group": {"type": "string", "enum": list(self.colors)},
                "canonical": {"type": "array", "items": {"type": "string"}},
                "synonyms": {"type": "array", "items": {"type": "string"}},
                "requires_color_word": {"type": "array", "items": {"type": "string"}},
            },
        }
        js = {
            "type": "object",
            "additionalProperties": False,
            "required": ["groups", "ambiguous"],
            "properties": {
                "groups": {"type": "array", "items": color_entry},
                "ambiguous": {"type": "array", "items": {"type": "string"}},
            },
        }
        return system, user, js

    def sleeves_and_parts_task(self, lang: str) -> tuple[str, str, dict]:
        """Tác vụ 3: sinh từ điển tay áo và các bộ phận/chi tiết không phải trang phục (hair, logo, stripes...)."""
        lang_cfg = self.language_config(lang)
        lang_name = lang_cfg["display_name"]
        system = (
            f"You are a linguist building a clean {lang_name} lexicon for sleeve lengths and non-clothing parts.\n"
            "Rules:\n"
            "- For each sleeve group, put 1-2 common everyday phrases in `canonical` and variants in `synonyms`.\n"
            "- In `parts`, list common non-clothing body parts, clothing details, patterns, and held non-bag objects "
            "that often carry a color in person descriptions (e.g., hair, skin, text, logo, stripes, collar, sole, laces, phone, background)."
        )
        lines = [f"Target language: {lang_name} ({lang})", "", "Sleeve groups:"]
        for group, desc in self.sleeves.items():
            lines.append(f"- {group}: {desc}")
        user = "\n".join(lines)

        sleeve_entry = {
            "type": "object",
            "additionalProperties": False,
            "required": ["group", "canonical", "synonyms"],
            "properties": {
                "group": {"type": "string", "enum": list(self.sleeves)},
                "canonical": {"type": "array", "items": {"type": "string"}},
                "synonyms": {"type": "array", "items": {"type": "string"}},
            },
        }
        js = {
            "type": "object",
            "additionalProperties": False,
            "required": ["sleeves", "parts"],
            "properties": {
                "sleeves": {"type": "array", "items": sleeve_entry},
                "parts": {"type": "array", "items": {"type": "string"}},
            },
        }
        return system, user, js
