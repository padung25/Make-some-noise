"""Gom câu trả lời zero-shot của LLM thành bộ từ điển hoàn chỉnh (lexicon.tsv + rules.yaml) cho attr_noise."""
from __future__ import annotations

import csv
import io
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from lexicon_llm.schema import Schema

COLUMNS = [
    "phrase",
    "attr_type",
    "group",
    "is_ambiguous",
    "can_replace",
    "requires_color_word",
]
TYPE_ORDER = ["top", "bottom", "footwear", "bag", "hat", "accessory", "sleeve", "color", "part"]
TONES = "̣̀́̃̉"
OLD_STYLE = re.compile(f"([ou])([{TONES}])([aey])")


class Norm:
    """Chuẩn hoá cụm từ giống attr_noise/text_norm.py để không có hai dòng trùng nghĩa sau chuẩn hoá."""

    def __init__(self, variants: dict[str, list[str]]):
        self.variants = {
            self.word(k): [self.word(x) for x in v]
            for k, v in variants.items()
        }

    @staticmethod
    def word(s: str) -> str:
        nfd = unicodedata.normalize("NFD", s.lower())
        fixed = OLD_STYLE.sub(lambda m: m.group(1) + m.group(3) + m.group(2), nfd)
        return unicodedata.normalize("NFC", fixed)

    def key(self, text: str) -> tuple[str, ...]:
        parts = []
        for token in re.findall(r"\w+", text):
            w = self.word(token)
            parts.extend(self.variants.get(w, [w]))
        return tuple(parts)

    def clean_surface(self, text: str) -> str:
        return " ".join(text.strip().lower().split())


@dataclass
class BuiltLexicon:
    lang: str
    rows: list[dict]
    rules: dict

    def tsv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in self.rows:
            writer.writerow([row[c] for c in COLUMNS])
        return buf.getvalue()

    def summary(self) -> dict:
        by_type = Counter(r["attr_type"] for r in self.rows)
        replaceable = sum(1 for r in self.rows if r["can_replace"] == 1)
        return {
            "language": self.lang,
            "total_rows": len(self.rows),
            "replaceable_rows": replaceable,
            "by_attr_type": {t: by_type[t] for t in TYPE_ORDER if by_type[t]},
        }


def build_lexicon(
    schema: Schema,
    lang: str,
    items_out: dict,
    colors_out: dict,
    extra_out: dict,
) -> BuiltLexicon:
    """Chuẩn hoá, lọc trùng, kiểm tra mã nhóm và dựng `lexicon.tsv` + `rules.yaml` cho ngôn ngữ `lang`."""
    lang_cfg = schema.language_config(lang)
    norm = Norm(lang_cfg.get("spelling_variants", {}))
    seen: dict[tuple[str, ...], dict] = {}

    def add_row(
        raw_phrase: str,
        attr_type: str,
        group: str = "",
        is_ambiguous: int = 0,
        can_replace: int = 0,
        requires_color_word: int = 0,
    ) -> None:
        surface = norm.clean_surface(raw_phrase)
        k = norm.key(surface)
        if not surface or not k:
            return
        if k in seen:
            # Nếu cụm đã xuất hiện ở cùng nhóm và lần này là canonical thì nâng cấp can_replace = 1
            existing = seen[k]
            if existing["attr_type"] == attr_type and existing["group"] == group and can_replace == 1:
                existing["can_replace"] = 1
            return
        seen[k] = {
            "phrase": surface,
            "attr_type": attr_type,
            "group": group,
            "is_ambiguous": int(is_ambiguous),
            "can_replace": int(can_replace) if not is_ambiguous else 0,
            "requires_color_word": int(requires_color_word) if attr_type == "color" else 0,
        }

    # 1. Món đồ rõ nhóm (canonical trước để ưu tiên can_replace = 1)
    for item_group in items_out.get("groups", []):
        slot = item_group["slot"]
        group = item_group["group"]
        if slot not in schema.item_slots or group not in schema.item_slots[slot]["groups"]:
            continue
        for phrase in item_group.get("canonical", []):
            add_row(phrase, slot, group, is_ambiguous=0, can_replace=1)
        for phrase in item_group.get("synonyms", []):
            add_row(phrase, slot, group, is_ambiguous=0, can_replace=0)

    # 2. Màu sắc rõ nhóm
    for color_group in colors_out.get("groups", []):
        group = color_group["group"]
        if group not in schema.colors:
            continue
        for phrase in color_group.get("canonical", []):
            add_row(phrase, "color", group, is_ambiguous=0, can_replace=1)
        for phrase in color_group.get("synonyms", []):
            add_row(phrase, "color", group, is_ambiguous=0, can_replace=0)
        for phrase in color_group.get("requires_color_word", []):
            add_row(phrase, "color", group, is_ambiguous=0, can_replace=0, requires_color_word=1)

    # 3. Tay áo rõ nhóm
    for sleeve_group in extra_out.get("sleeves", []):
        group = sleeve_group["group"]
        if group not in schema.sleeves:
            continue
        for phrase in sleeve_group.get("canonical", []):
            add_row(phrase, "sleeve", group, is_ambiguous=0, can_replace=1)
        for phrase in sleeve_group.get("synonyms", []):
            add_row(phrase, "sleeve", group, is_ambiguous=0, can_replace=0)

    # 4. Phụ kiện, cụm mơ hồ, và bộ phận không phải trang phục (ưu tiên thấp hơn cụm rõ nhóm)
    for phrase in items_out.get("accessories", []):
        add_row(phrase, "accessory", "", is_ambiguous=1, can_replace=0)

    for amb_group in items_out.get("ambiguous", []):
        slot = amb_group["slot"]
        if slot in schema.item_slots:
            for phrase in amb_group.get("phrases", []):
                add_row(phrase, slot, "", is_ambiguous=1, can_replace=0)

    for phrase in colors_out.get("ambiguous", []):
        add_row(phrase, "color", "", is_ambiguous=1, can_replace=0)

    for phrase in extra_out.get("parts", []):
        add_row(phrase, "part", "", is_ambiguous=1, can_replace=0)

    # Đảm bảo mỗi nhóm rõ có ít nhất một cụm can_replace = 1 (nếu có dòng nào thuộc nhóm đó)
    by_group: dict[tuple[str, str], list[dict]] = {}
    for row in seen.values():
        if row["is_ambiguous"] == 0 and row["group"]:
            by_group.setdefault((row["attr_type"], row["group"]), []).append(row)
    for group_rows in by_group.values():
        if not any(r["can_replace"] == 1 for r in group_rows):
            group_rows[0]["can_replace"] = 1

    order = {t: i for i, t in enumerate(TYPE_ORDER)}
    sorted_rows = sorted(
        seen.values(),
        key=lambda r: (
            order.get(r["attr_type"], len(order)),
            r["is_ambiguous"],
            r["group"],
            -r["can_replace"],
            r["phrase"],
        ),
    )

    rules = {
        "language": lang,
        "color_position": lang_cfg["color_position"],
        "sleeve_position": lang_cfg["sleeve_position"],
        "color_modifier_position": lang_cfg["color_modifier_position"],
        "clause_separators": lang_cfg["clause_separators"],
        "max_gap_words": lang_cfg["max_gap_words"],
        "max_negation_gap": lang_cfg["max_negation_gap"],
        "color_markers": list(lang_cfg.get("color_markers", [])),
        "color_bridges": list(lang_cfg.get("color_bridges", [])),
        "color_modifiers": list(lang_cfg.get("color_modifiers", [])),
        "color_stop_words": list(lang_cfg.get("color_stop_words", [])),
        "negation_words": list(lang_cfg.get("negation_words", [])),
        "spelling_variants": dict(lang_cfg.get("spelling_variants", {})),
        "confusable": dict(schema.confusable),
    }
    return BuiltLexicon(lang=lang, rows=sorted_rows, rules=rules)
