"""Chuẩn hoá và tách từ cho cả tiếng Việt và tiếng Anh.

Chuẩn hoá chỉ dùng để tra từ điển. Khi sinh nhiễu, ta thay trực tiếp trên `char_span` của caption gốc,
nên mỗi token lưu vị trí ký tự `[start, end)` và số thứ tự mệnh đề (`clause`).
"""
import re
import unicodedata
from typing import NamedTuple

WORD = re.compile(r"\w+")
TONES = "̣̀́̃̉"  # dấu thanh tiếng Việt ở dạng tách rời (NFD)
OLD_STYLE = re.compile(f"([ou])([{TONES}])([aey])")  # gộp kiểu đặt dấu cũ/mới: "hòa" -> "hoà"


class Token(NamedTuple):
    norm: str    # dạng chuẩn hoá để tra từ điển
    start: int   # vị trí bắt đầu trong caption gốc
    end: int     # vị trí kết thúc trong caption gốc
    clause: int  # chỉ số mệnh đề (tăng khi gặp dấu trong clause_separators)


def normalize_word(word: str) -> str:
    """Chữ thường, NFC, và thống nhất vị trí dấu thanh cho tiếng Việt (không ảnh hưởng tiếng Anh)."""
    nfd = unicodedata.normalize("NFD", word.lower())
    fixed = OLD_STYLE.sub(lambda m: m.group(1) + m.group(3) + m.group(2), nfd)
    return unicodedata.normalize("NFC", fixed)


def tokenize(
    text: str,
    spelling_variants: dict[str, list[str]],
    clause_separators: str,
) -> list[Token]:
    """Tách câu thành danh sách Token đã chuẩn hoá; biến thể chính tả 1 -> nhiều từ dùng chung span gốc."""
    tokens = []
    clause = 0
    prev_end = 0
    for m in WORD.finditer(text):
        clause += sum(ch in clause_separators for ch in text[prev_end:m.start()])
        prev_end = m.end()
        norm = normalize_word(m.group())
        for part in spelling_variants.get(norm, [norm]):
            tokens.append(Token(part, m.start(), m.end(), clause))
    return tokens
