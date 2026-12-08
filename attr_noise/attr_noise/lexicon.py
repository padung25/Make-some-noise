"""Đọc từ điển ngôn ngữ (`lexicon.tsv` + `rules.yaml`) và bóc tách thuộc tính trong một caption.

Hỗ trợ cả tiếng Việt (`vi`) và tiếng Anh (`en`), hoàn toàn độc lập với bộ dữ liệu.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from attr_noise.text_norm import Token, normalize_word, tokenize

LEXICONS_DIR = Path(__file__).resolve().parent / "lexicons"
LEXICON_COLUMNS = (
    "phrase",
    "attr_type",
    "group",
    "is_ambiguous",
    "can_replace",
    "requires_color_word",
)
ITEM_TYPES = ("top", "bottom", "footwear", "bag", "hat", "accessory")
EDITABLE_ITEM_TYPES = ("top", "bottom", "footwear", "bag", "hat")


@dataclass(frozen=True)
class Entry:
    """Một dòng trong `lexicon.tsv`."""
    phrase: str
    tokens: tuple[str, ...]
    attr_type: str
    group: str | None
    is_ambiguous: bool
    can_replace: bool
    requires_color_word: bool


@dataclass
class Match:
    """Một cụm từ điển khớp trên dãy token [start, end)."""
    start: int
    end: int
    entry: Entry
    anchored: bool = False

    def span(self, tokens: list[Token]) -> tuple[int, int]:
        return tokens[self.start].start, tokens[self.end - 1].end


@dataclass
class Item:
    """Một món đồ nhận diện được trong caption."""
    item_id: int
    match: Match
    colors: list[int] = field(default_factory=list)
    sleeves: list[int] = field(default_factory=list)

    @property
    def attr_type(self) -> str:
        return self.match.entry.attr_type

    @property
    def group(self) -> str | None:
        return self.match.entry.group


@dataclass
class Attribute:
    """Một thuộc tính bóc tách được: màu (`family="color"`) hoặc loại đồ / tay áo (`family="type"`)."""
    attr_id: int
    family: str                # "color" | "type"
    attr_type: str             # color | top | bottom | footwear | bag | hat | sleeve
    group: str | None
    item_id: int | None
    char_span: tuple[int, int]
    anchored: bool
    valid: bool = True
    reason: str | None = None

    def reject(self, reason: str) -> None:
        if self.valid:
            self.valid = False
            self.reason = reason


class Lexicon:
    @classmethod
    def for_language(cls, lang: str) -> "Lexicon":
        """Tải từ điển ngôn ngữ tích hợp sẵn (`vi` hoặc `en`)."""
        lex_dir = LEXICONS_DIR / lang
        if not lex_dir.is_dir():
            available = ", ".join(sorted(p.name for p in LEXICONS_DIR.iterdir() if p.is_dir()))
            raise ValueError(f"Chưa có từ điển tích hợp cho ngôn ngữ '{lang}' (có sẵn: {available})")
        return cls.from_dir(lex_dir)

    @classmethod
    def from_dir(cls, lexicon_dir: str | Path) -> "Lexicon":
        """Tải từ điển từ một thư mục chứa `lexicon.tsv` và `rules.yaml` (ví dụ đầu ra của `lexicon_llm`)."""
        d = Path(lexicon_dir)
        return cls(d / "lexicon.tsv", d / "rules.yaml")

    def __init__(self, lexicon_tsv: str | Path, rules_yaml: str | Path):
        self.tsv_path = Path(lexicon_tsv)
        self.rules_path = Path(rules_yaml)
        self.rules = yaml.safe_load(self.rules_path.read_text(encoding="utf-8"))

        self.language: str = self.rules.get("language", "unknown")
        self.color_position: str = self.rules.get("color_position", "after")
        self.sleeve_position: str = self.rules.get("sleeve_position", "after")
        self.color_modifier_position: str = self.rules.get("color_modifier_position", "after")
        self.clause_separators: str = self.rules.get("clause_separators", ",;.:!?")
        self.max_gap_words: int = int(self.rules.get("max_gap_words", 4))
        self.max_negation_gap: int = int(self.rules.get("max_negation_gap", 3))

        self.variants = {
            normalize_word(k): [normalize_word(x) for x in v]
            for k, v in self.rules.get("spelling_variants", {}).items()
        }
        self.markers = self._word_set("color_markers")
        self.bridges = self._word_set("color_bridges")
        self.modifiers = self._word_set("color_modifiers")
        self.color_stop_words = self._word_set("color_stop_words")
        self.negations = self._word_set("negation_words")

        self.confusable: dict[str, set[frozenset[str]]] = {}
        for attr_type, pairs in (self.rules.get("confusable") or {}).items():
            self.confusable[attr_type] = {frozenset(pair) for pair in pairs if len(pair) == 2}

        self.entries = self._read_tsv(self.tsv_path)
        self.max_n = max((len(k) for k in self.entries), default=1)

    def _word_set(self, key: str) -> set[str]:
        return {normalize_word(w) for w in self.rules.get(key, [])}

    def _read_tsv(self, path: Path) -> dict[tuple[str, ...], Entry]:
        entries: dict[tuple[str, ...], Entry] = {}
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fieldnames = reader.fieldnames or []
            missing = [c for c in LEXICON_COLUMNS if c not in fieldnames]
            if missing:
                raise ValueError(f"{path}: thiếu cột {', '.join(missing)}")
            for raw in reader:
                row = {k: (v or "").strip() for k, v in raw.items() if k}
                if not row.get("phrase"):
                    continue
                if row["is_ambiguous"] not in ("0", "1"):
                    raise ValueError(f"is_ambiguous phải là 0 hoặc 1: {row['phrase']}")
                if row["can_replace"] not in ("0", "1"):
                    raise ValueError(f"can_replace phải là 0 hoặc 1: {row['phrase']}")
                toks = tuple(t.norm for t in self.tokenize(row["phrase"]))
                if not toks:
                    continue
                entry = Entry(
                    phrase=row["phrase"],
                    tokens=toks,
                    attr_type=row["attr_type"],
                    group=row["group"] or None,
                    is_ambiguous=row["is_ambiguous"] == "1",
                    can_replace=row["can_replace"] == "1",
                    requires_color_word=row["requires_color_word"] == "1",
                )
                if toks in entries:
                    raise ValueError(f"cụm bị khai báo trùng sau chuẩn hoá: {row['phrase']}")
                entries[toks] = entry
        return entries

    def tokenize(self, text: str) -> list[Token]:
        return tokenize(text, self.variants, self.clause_separators)

    def match(self, tokens: list[Token]) -> list[Match]:
        """Khớp cụm dài nhất từ trái sang phải trong cùng mệnh đề; tự gộp từ sắc độ vào cụm màu."""
        words = [t.norm for t in tokens]
        out: list[Match] = []
        i = 0
        while i < len(words):
            hit = None
            max_len = min(self.max_n, len(words) - i)
            for n in range(max_len, 0, -1):
                if tokens[i + n - 1].clause != tokens[i].clause:
                    continue
                entry = self.entries.get(tuple(words[i:i + n]))
                if entry is not None:
                    hit = Match(i, i + n, entry)
                    break
            if hit is None:
                i += 1
                continue

            if hit.entry.attr_type == "color":
                if self.color_modifier_position == "after":
                    while (
                        hit.end < len(words)
                        and tokens[hit.end].clause == tokens[hit.start].clause
                        and words[hit.end] in self.modifiers
                    ):
                        hit.end += 1
                elif self.color_modifier_position == "before":
                    last_end = out[-1].end if out else 0
                    while (
                        hit.start > last_end
                        and tokens[hit.start - 1].clause == tokens[hit.start].clause
                        and words[hit.start - 1] in self.modifiers
                    ):
                        hit.start -= 1

                hit.anchored = (
                    hit.start > 0
                    and tokens[hit.start - 1].clause == tokens[hit.start].clause
                    and words[hit.start - 1] in self.markers
                )
            out.append(hit)
            i = hit.end
        return out

    def recognize(self, caption: str) -> dict:
        """Nhận diện các thuộc tính hợp lệ và không hợp lệ (kèm lý do) trong một caption."""
        tokens = self.tokenize(caption)
        matches = self.match(tokens)
        item_matches = [m for m in matches if m.entry.attr_type in ITEM_TYPES]
        items = [Item(i, m) for i, m in enumerate(item_matches)]

        attributes: list[Attribute] = []
        for m in matches:
            if m.entry.attr_type == "sleeve":
                attributes.append(self._sleeve_attr(len(attributes), m, items, tokens))
            elif m.entry.attr_type == "color":
                attributes.append(self._color_attr(len(attributes), m, matches, items, tokens))

        for it in items:
            if it.attr_type in EDITABLE_ITEM_TYPES:
                attr = Attribute(
                    attr_id=len(attributes),
                    family="type",
                    attr_type=it.attr_type,
                    group=it.group,
                    item_id=it.item_id,
                    char_span=it.match.span(tokens),
                    anchored=False,
                )
                if it.match.entry.is_ambiguous:
                    attr.reject("ambiguous")
                attributes.append(attr)

        self._reject_negated(items, attributes, tokens)
        self._reject_multi_color(items, attributes)
        return {
            "tokens": tokens,
            "matches": matches,
            "items": items,
            "attributes": attributes,
        }

    def _sleeve_attr(self, attr_id: int, m: Match, items: list[Item], tokens: list[Token]) -> Attribute:
        clause = tokens[m.start].clause
        if self.sleeve_position == "before":
            candidates = [
                it for it in items
                if it.attr_type == "top" and it.match.start >= m.end and tokens[it.match.start].clause == clause
            ]
            top = candidates[0] if candidates else None
        else:
            candidates = [
                it for it in items
                if it.attr_type == "top" and it.match.end <= m.start and tokens[it.match.start].clause == clause
            ]
            top = candidates[-1] if candidates else None

        attr = Attribute(
            attr_id=attr_id,
            family="type",
            attr_type="sleeve",
            group=m.entry.group,
            item_id=top.item_id if top is not None else None,
            char_span=m.span(tokens),
            anchored=False,
        )
        if top is None:
            attr.reject("unattached")
        elif m.entry.is_ambiguous:
            attr.reject("ambiguous")
        else:
            top.sleeves.append(attr_id)
        return attr

    def _color_attr(
        self,
        attr_id: int,
        m: Match,
        matches: list[Match],
        items: list[Item],
        tokens: list[Token],
    ) -> Attribute:
        attr = Attribute(
            attr_id=attr_id,
            family="color",
            attr_type="color",
            group=m.entry.group,
            item_id=None,
            char_span=m.span(tokens),
            anchored=m.anchored,
        )
        owner, n_other = self._color_owner(m, matches, items, tokens)
        if owner is None or n_other > self.max_gap_words:
            attr.reject("unattached")
        elif owner[0] == "part":
            attr.reject("color_of_part")
        else:
            attr.item_id = owner[1]
            items[owner[1]].colors.append(attr_id)
            if m.entry.requires_color_word and not m.anchored:
                attr.reject("needs_color_word")
            elif m.entry.is_ambiguous:
                attr.reject("ambiguous")
        return attr

    def _color_owner(self, m: Match, matches: list[Match], items: list[Item], tokens: list[Token]):
        unit_at = {}
        for it in items:
            for k in range(it.match.start, it.match.end):
                unit_at[k] = ("item", it.item_id)
        for x in matches:
            if x.entry.attr_type == "part":
                for k in range(x.start, x.end):
                    unit_at[k] = ("part", None)

        owner_of = {k: x for x in matches for k in range(x.start, x.end)}
        if self.color_position == "after":
            return self._scan_owner(m, unit_at, owner_of, tokens, direction=-1)
        if self.color_position == "before":
            return self._scan_owner(m, unit_at, owner_of, tokens, direction=1)

        # before_or_after (tiếng Anh): ưu tiên nhìn về trước ("white shirt"), không thấy mới nhìn lùi ("shirt is white")
        owner, gap = self._scan_owner(m, unit_at, owner_of, tokens, direction=1)
        if owner is not None and gap <= self.max_gap_words:
            return owner, gap
        return self._scan_owner(m, unit_at, owner_of, tokens, direction=-1)

    def _scan_owner(self, m: Match, unit_at: dict, owner_of: dict, tokens: list[Token], direction: int):
        clause = tokens[m.start].clause
        k = m.start - 1 if direction < 0 else m.end
        n_other = 0
        while 0 <= k < len(tokens) and tokens[k].clause == clause:
            if k in unit_at:
                return unit_at[k], n_other
            x = owner_of.get(k)
            if x is not None and x.entry.attr_type == "color":
                k = x.start - 1 if direction < 0 else x.end
                continue
            if tokens[k].norm in self.color_stop_words:
                nxt = k + direction
                if 0 <= nxt < len(tokens) and tokens[nxt].clause == clause:
                    nx = owner_of.get(nxt)
                    if nx is not None and nx.entry.attr_type == "color":
                        k = nxt
                        continue
                break
            is_allowed = (
                tokens[k].norm in self.bridges
                or tokens[k].norm in self.modifiers
                or (x is not None and x.entry.attr_type == "sleeve")
            )
            if not is_allowed:
                n_other += 1
            k += direction
        return None, n_other

    def _reject_negated(self, items: list[Item], attributes: list[Attribute], tokens: list[Token]) -> None:
        if not self.negations:
            return
        for it in items:
            clause = tokens[it.match.start].clause
            start = max(0, it.match.start - self.max_negation_gap)
            is_negated = any(
                tokens[k].clause == clause and tokens[k].norm in self.negations
                for k in range(start, it.match.start)
            )
            if is_negated:
                for attr in attributes:
                    if attr.item_id == it.item_id:
                        attr.reject("negated")

    @staticmethod
    def _reject_multi_color(items: list[Item], attributes: list[Attribute]) -> None:
        for it in items:
            if len(it.colors) >= 2:
                for attr_id in it.colors:
                    attributes[attr_id].reject("multi_color")
