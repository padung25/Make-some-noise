"""Bộ sinh nhiễu thuộc tính độc lập với bộ dữ liệu (hỗ trợ cả tiếng Việt và tiếng Anh).

Tối ưu 1: chỉ thay bằng các cụm phổ thông (`can_replace=1`) để tránh lộ từ hiếm.
Tối ưu 2: loại trừ các cặp dễ nhầm về mặt thị giác (`confusable` trong `rules.yaml`) mà không cần sibling caption.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from attr_noise.lexicon import Attribute, Entry, Lexicon

FAMILIES = ("color", "type")


def caption_rng(seed: int, key: str) -> np.random.Generator:
    """Bộ ngẫu nhiên riêng cho từng caption: tái lập 100%, không phụ thuộc thứ tự duyệt."""
    h = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng([int(seed), h])


def match_case(old: str, new: str) -> str:
    """Giữ kiểu viết hoa cơ bản (toàn hoa hoặc viết hoa chữ đầu) của cụm gốc."""
    if not old or not new:
        return new
    if old.isupper() and len(old) > 1:
        return new.upper()
    if old[0].isupper():
        return new[0].upper() + new[1:]
    return new


@dataclass
class Edit:
    """Một chỗ sửa thuộc tính trên caption gốc."""
    attr_id: int
    family: str                   # "color" | "type"
    attr_type: str                # color | top | bottom | footwear | bag | hat | sleeve
    item_id: int | None
    old: str
    new: str
    old_group: str
    new_group: str
    span_old: tuple[int, int]
    span_new: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "attr_type": self.attr_type,
            "item_id": self.item_id,
            "old": self.old,
            "new": self.new,
            "old_group": self.old_group,
            "new_group": self.new_group,
            "span_old": list(self.span_old),
            "span_new": list(self.span_new),
        }


def apply_edits(caption: str, edits: list[Edit]) -> tuple[str, list[Edit]]:
    """Thay các span trên caption gốc, giữ nguyên từng ký tự ngoài các span đó."""
    ordered = sorted(edits, key=lambda e: e.span_old)
    for a, b in zip(ordered, ordered[1:]):
        if a.span_old[1] > b.span_old[0]:
            raise ValueError(f"Hai span chồng lấn: {a.span_old} và {b.span_old}")

    out = []
    pos = 0
    cur_len = 0
    applied: list[Edit] = []
    for e in ordered:
        start, end = e.span_old
        unchanged = caption[pos:start]
        out.append(unchanged)
        cur_len += len(unchanged)
        new_span = (cur_len, cur_len + len(e.new))
        out.append(e.new)
        cur_len += len(e.new)
        pos = end
        applied.append(
            Edit(
                attr_id=e.attr_id,
                family=e.family,
                attr_type=e.attr_type,
                item_id=e.item_id,
                old=e.old,
                new=e.new,
                old_group=e.old_group,
                new_group=e.new_group,
                span_old=e.span_old,
                span_new=new_span,
            )
        )
    out.append(caption[pos:])
    return "".join(out), applied


class AttributeNoise:
    @classmethod
    def for_language(cls, lang: str) -> "AttributeNoise":
        return cls(Lexicon.for_language(lang))

    @classmethod
    def from_dir(cls, lexicon_dir: str | Path) -> "AttributeNoise":
        return cls(Lexicon.from_dir(lexicon_dir))

    def __init__(self, lexicon: Lexicon):
        self.lexicon = lexicon
        # Pool thay thế chỉ lấy các cụm rõ nhóm có can_replace=1 (Tối ưu 1)
        self.replace_pools: dict[tuple[str, str], list[Entry]] = {}
        self.groups_by_type: dict[str, list[str]] = {}
        for entry in lexicon.entries.values():
            if not entry.is_ambiguous and entry.can_replace and entry.group:
                key = (entry.attr_type, entry.group)
                self.replace_pools.setdefault(key, []).append(entry)
                groups = self.groups_by_type.setdefault(entry.attr_type, [])
                if entry.group not in groups:
                    groups.append(entry.group)

        for key in self.replace_pools:
            self.replace_pools[key].sort(key=lambda e: e.phrase)
        for attr_type in self.groups_by_type:
            self.groups_by_type[attr_type].sort()

    def _banned_groups(self, attr: Attribute) -> set[str]:
        """Loại bỏ nhóm gốc và các cặp dễ nhầm thị giác trong `rules.yaml` (Tối ưu 2)."""
        banned = {attr.group} if attr.group else set()
        for pair in self.lexicon.confusable.get(attr.attr_type, ()):
            if attr.group in pair:
                banned |= set(pair)
        return banned

    def _phrases_for(self, attr_type: str, group: str, anchored: bool) -> list[Entry]:
        out = []
        for entry in self.replace_pools.get((attr_type, group), []):
            if entry.requires_color_word and not anchored:
                continue
            out.append(entry)
        return out

    def _draw_edit(self, caption: str, attr: Attribute, rng: np.random.Generator) -> Edit | None:
        if not attr.group:
            return None
        banned = self._banned_groups(attr)
        candidate_groups = [
            g
            for g in self.groups_by_type.get(attr.attr_type, [])
            if g not in banned and self._phrases_for(attr.attr_type, g, attr.anchored)
        ]
        if not candidate_groups:
            return None

        new_group = candidate_groups[int(rng.integers(len(candidate_groups)))]
        phrases = self._phrases_for(attr.attr_type, new_group, attr.anchored)
        chosen = phrases[int(rng.integers(len(phrases)))]
        old_text = caption[attr.char_span[0]:attr.char_span[1]]
        new_text = match_case(old_text, chosen.phrase)
        return Edit(
            attr_id=attr.attr_id,
            family=attr.family,
            attr_type=attr.attr_type,
            item_id=attr.item_id,
            old=old_text,
            new=new_text,
            old_group=attr.group,
            new_group=new_group,
            span_old=attr.char_span,
        )

    def inject(
        self,
        caption: str,
        *,
        families: tuple[str, ...] = FAMILIES,
        mode: str = "all",
        noise_prob: float = 1.0,
        k: int | None = None,
        seed: int = 0,
        uid: str | None = None,
    ) -> tuple[str, list[Edit]]:
        """Bóc tách và thay thế thuộc tính trên một caption độc lập.

        mode:
        - "all": đổi toàn bộ thuộc tính hợp lệ thuộc `families`.
        - "prob": đổi từng thuộc tính độc lập với xác suất `noise_prob`.
        - "k": đổi đúng `k` thuộc tính (ưu tiên các món khác nhau); nếu câu không đủ `k` thuộc tính thì giữ nguyên.
        """
        if mode not in ("all", "prob", "k"):
            raise ValueError(f"mode không hợp lệ: {mode} (chọn all | prob | k)")
        if not 0.0 <= noise_prob <= 1.0:
            raise ValueError("noise_prob phải nằm trong [0, 1]")
        if mode == "k" and (k is None or k < 1):
            raise ValueError("mode='k' yêu cầu k >= 1")

        rng = caption_rng(seed, caption if uid is None else uid)
        rec = self.lexicon.recognize(caption)
        valid_attrs = [a for a in rec["attributes"] if a.valid and a.family in families]
        if not valid_attrs:
            return caption, []

        candidates: list[Edit] = []
        for attr in valid_attrs:
            edit = self._draw_edit(caption, attr, rng)
            if edit is not None:
                candidates.append(edit)
        if not candidates:
            return caption, []

        if mode == "all":
            chosen = candidates
        elif mode == "prob":
            flags = rng.random(len(candidates)) < noise_prob
            chosen = [e for e, keep in zip(candidates, flags) if keep]
        else:
            if len(candidates) < k:
                return caption, []
            perm = [candidates[i] for i in rng.permutation(len(candidates))]
            seen_items = set()
            first = []
            rest = []
            for e in perm:
                if e.item_id in seen_items:
                    rest.append(e)
                else:
                    first.append(e)
                    seen_items.add(e.item_id)
            chosen = (first + rest)[:k]

        if not chosen:
            return caption, []
        return apply_edits(caption, chosen)
