"""Unit tests for English (`en`) attribute recognition and noise injection."""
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
    return Lexicon.for_language("en")


@pytest.fixture(scope="module")
def noiser(lx):
    return AttributeNoise(lx)


CAP = "A woman wearing a white short-sleeved t-shirt, dark blue jeans, and black sneakers."


def test_recognize_basic_english(lx):
    rec = lx.recognize(CAP)
    valid = [(a.family, a.attr_type, a.group) for a in rec["attributes"] if a.valid]
    assert ("color", "color", "white") in valid
    assert ("type", "sleeve", "short_sleeve") in valid
    assert ("type", "top", "tshirt") in valid
    assert ("color", "color", "blue") in valid
    assert ("type", "bottom", "long_pants") in valid
    assert ("color", "color", "black") in valid
    assert ("type", "footwear", "sneakers") in valid


def test_english_non_clothing_parts_untouched(noiser):
    cap = "A man with black hair wearing a red hoodie with white stripes and holding a gray phone."
    noisy, edits = noiser.inject(cap, families=("color",), seed=0)
    assert [e.old for e in edits] == ["red"]
    assert "with black hair" in noisy
    assert "with white stripes" in noisy
    assert "a gray phone" in noisy


def test_english_post_nominal_color_and_stop_words(lx):
    cap = "A man whose jacket is red and pants are black."
    rec = lx.recognize(cap)
    valid_colors = sorted(a.group for a in rec["attributes"] if a.family == "color" and a.valid)
    assert valid_colors == ["black", "red"]


def test_english_negation_and_multi_color(lx):
    neg = lx.recognize("A man not wearing a cap, wearing a blue jacket.")["attributes"]
    valid_types = [a.group for a in neg if a.family == "type" and a.valid]
    assert valid_types == ["jacket"]

    multi = lx.recognize("A woman wearing a black and white t-shirt.")["attributes"]
    color_reasons = [a.reason for a in multi if a.family == "color"]
    assert color_reasons == ["multi_color", "multi_color"]


def test_english_canonical_and_confusable(noiser):
    cap = "A person wearing a black jacket and red slippers."
    seen_tops = set()
    seen_black = set()
    seen_red = set()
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
            elif e.old == "black":
                seen_black.add(e.new_group)
            elif e.old == "red":
                seen_red.add(e.new_group)

    assert "hoodie" not in seen_tops
    assert "sandals" not in seen_footwear
    assert "gray" not in seen_black
    assert "pink" not in seen_red


def test_english_spans_modes_and_reproducibility(noiser):
    noisy1, edits1 = noiser.inject(CAP, mode="all", seed=42)
    noisy2, edits2 = noiser.inject(CAP, mode="all", seed=42)
    assert noisy1 == noisy2
    assert len(edits1) == 7
    assert outside_spans(CAP, [e.span_old for e in edits1]) == outside_spans(noisy1, [e.span_new for e in edits1])
    for e in edits1:
        assert noisy1[e.span_new[0]:e.span_new[1]] == e.new

    noisy_k, edits_k = noiser.inject(CAP, mode="k", k=2, seed=1)
    assert len(edits_k) == 2
    assert len({e.item_id for e in edits_k}) == 2
    assert noisy_k != CAP
