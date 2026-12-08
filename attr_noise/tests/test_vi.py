"""Kiểm thử nhận diện và sinh nhiễu thuộc tính cho tiếng Việt (`vi`)."""
import pytest

from attr_noise import AttributeNoise, Lexicon


def outside_spans(text: str, spans: list[tuple[int, int]]) -> str:
    out = []
    pos = 0
    for s, e in sorted(spans):
        out.append(text[pos:s])
        pos = e
    out.append(text[pos:])
    return "\x00".join(out)


@pytest.fixture(scope="module")
def lx():
    return Lexicon.for_language("vi")


@pytest.fixture(scope="module")
def noiser(lx):
    return AttributeNoise(lx)


CAP = "Người phụ nữ mặc áo phông cộc tay màu trắng, quần bò xanh nước biển, đeo ba lô đen, đi giày thể thao trắng."


def test_recognize_basic_vietnamese(lx):
    rec = lx.recognize(CAP)
    valid = [(a.family, a.attr_type, a.group) for a in rec["attributes"] if a.valid]
    assert ("type", "top", "tshirt") in valid
    assert ("type", "sleeve", "short_sleeve") in valid
    assert ("color", "color", "white") in valid
    assert ("type", "bottom", "long_pants") in valid
    assert ("color", "color", "blue") in valid
    assert ("type", "bag", "backpack") in valid
    assert ("type", "footwear", "sneakers") in valid


def test_spelling_variants_and_color_anchor(lx):
    rec1 = lx.recognize("đeo balo màu xám")
    rec2 = lx.recognize("đeo ba lô mầu xám")
    v1 = [(a.attr_type, a.group) for a in rec1["attributes"] if a.valid]
    v2 = [(a.attr_type, a.group) for a in rec2["attributes"] if a.valid]
    assert v1 == v2 == [("color", "gray"), ("bag", "backpack")]

    anchored = lx.recognize("mặc áo phông mầu da")["attributes"]
    unanchored = lx.recognize("mặc áo phông da trắng")["attributes"]
    assert any(a.attr_type == "color" and a.group == "brown_beige" and a.valid for a in anchored)
    assert not any(a.attr_type == "color" and a.group == "brown_beige" and a.valid for a in unanchored)


def test_non_clothing_parts_untouched(noiser):
    cap = "Nam thanh niên tóc dài màu đen, mặc áo phông trắng có chữ màu đỏ và sọc xanh lá."
    noisy, edits = noiser.inject(cap, families=("color",), seed=0)
    assert [e.old for e in edits] == ["trắng"]
    assert noisy.startswith("Nam thanh niên tóc dài màu đen, mặc áo phông ")
    assert noisy.endswith(" có chữ màu đỏ và sọc xanh lá.")


def test_negation_and_multi_color_skipped(lx):
    neg = lx.recognize("Cô ấy không đeo kính màu đen, mặc áo phông trắng.")["attributes"]
    valid_colors = [a.group for a in neg if a.family == "color" and a.valid]
    assert valid_colors == ["white"]

    multi = lx.recognize("Mặc áo phông màu trắng đen.")["attributes"]
    color_reasons = [a.reason for a in multi if a.family == "color"]
    assert color_reasons == ["multi_color", "multi_color"]


def test_ao_dai_tay_does_not_collide(lx):
    rec = lx.recognize("mặc áo dài tay màu đỏ")
    valid = [(a.attr_type, a.group) for a in rec["attributes"] if a.valid]
    assert ("sleeve", "long_sleeve") in valid
    assert ("color", "red") in valid


def test_canonical_only_replacements_and_confusable_excluded(noiser):
    # Tối ưu 1: cụm thay thế luôn nằm trong tập can_replace=1 (không phát sinh từ hiếm như "áo măng tô" hay "đỏ thẫm")
    # Tối ưu 2: không đổi các cặp dễ nhầm (jacket <-> hoodie, black <-> gray, red <-> pink)
    cap = "mặc áo khoác màu đen, đi dép lê màu đỏ"
    seen_tops = set()
    seen_black_repl = set()
    seen_red_repl = set()
    seen_footwear = set()
    for seed in range(150):
        _, edits = noiser.inject(cap, seed=seed)
        for e in edits:
            pool_phrases = {x.phrase for x in noiser.replace_pools[(e.attr_type, e.new_group)]}
            assert e.new.lower() in pool_phrases
            if e.attr_type == "top":
                seen_tops.add(e.new_group)
            elif e.attr_type == "footwear":
                seen_footwear.add(e.new_group)
            elif e.old == "đen":
                seen_black_repl.add(e.new_group)
            elif e.old == "đỏ":
                seen_red_repl.add(e.new_group)

    assert "hoodie" not in seen_tops
    assert "sandals" not in seen_footwear
    assert "gray" not in seen_black_repl
    assert "pink" not in seen_red_repl


def test_modes_case_spans_and_reproducibility(noiser):
    noisy1, edits1 = noiser.inject(CAP, mode="all", seed=7)
    noisy2, edits2 = noiser.inject(CAP, mode="all", seed=7)
    assert noisy1 == noisy2
    assert [e.to_dict() for e in edits1] == [e.to_dict() for e in edits2]
    assert outside_spans(CAP, [e.span_old for e in edits1]) == outside_spans(noisy1, [e.span_new for e in edits1])
    for e in edits1:
        assert noisy1[e.span_new[0]:e.span_new[1]] == e.new

    noisy_k, edits_k = noiser.inject(CAP, mode="k", k=2, seed=3)
    assert len(edits_k) == 2
    assert len({e.item_id for e in edits_k}) == 2
    assert noisy_k != CAP

    assert noiser.inject(CAP, mode="prob", noise_prob=0.0, seed=0) == (CAP, [])

    # Giữ viết hoa chữ đầu
    noisy_cap, edits_cap = noiser.inject("Áo phông màu trắng.", families=("type",), seed=1)
    assert len(edits_cap) == 1 and edits_cap[0].new[0].isupper()
    assert noisy_cap.startswith(edits_cap[0].new)
