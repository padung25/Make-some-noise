"""Test không gọi API: LLM được thay bằng hàm giả trả JSON cố định cho cả tiếng Việt (vi) và tiếng Anh (en)."""
import csv
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

from lexicon_llm import run
from lexicon_llm.build import COLUMNS, build_lexicon
from lexicon_llm.llm import LLM, LLMError, LLMFatal
from lexicon_llm.run import LexiconGenerator
from lexicon_llm.schema import Schema

ROOT = Path(__file__).resolve().parents[1]
ATTR_ROOT = ROOT.parent / "attr_noise"
SCHEMA = Schema(ROOT / "schema.yaml")


FAKE_ANSWERS = {
    "items_vi": {
        "groups": [
            {"slot": "top", "group": "tshirt", "canonical": ["áo phông", "áo thun"], "synonyms": ["áo pull"]},
            {"slot": "top", "group": "jacket", "canonical": ["áo khoác"], "synonyms": ["áo măng tô"]},
            {"slot": "bottom", "group": "long_pants", "canonical": ["quần dài", "quần bò"], "synonyms": ["quần kaki"]},
            {"slot": "bottom", "group": "shorts", "canonical": ["quần đùi"], "synonyms": ["quần cộc"]},
            {"slot": "bag", "group": "backpack", "canonical": ["ba lô"], "synonyms": ["balo"]},
            {"slot": "bag", "group": "handbag", "canonical": ["túi xách"], "synonyms": []},
        ],
        "ambiguous": [{"slot": "top", "phrases": ["áo"]}],
        "accessories": ["kính", "khẩu trang"],
    },
    "colors_vi": {
        "groups": [
            {"group": "black", "canonical": ["đen"], "synonyms": ["đen tuyền"], "requires_color_word": []},
            {"group": "white", "canonical": ["trắng"], "synonyms": ["trắng tinh"], "requires_color_word": []},
            {"group": "red", "canonical": ["đỏ"], "synonyms": ["đỏ thẫm"], "requires_color_word": []},
            {"group": "brown_beige", "canonical": ["nâu"], "synonyms": [], "requires_color_word": ["da"]},
        ],
        "ambiguous": ["xanh"],
    },
    "sleeves_parts_vi": {
        "sleeves": [
            {"group": "short_sleeve", "canonical": ["cộc tay"], "synonyms": ["tay ngắn"]},
            {"group": "long_sleeve", "canonical": ["dài tay"], "synonyms": ["tay dài"]},
        ],
        "parts": ["tóc", "chữ", "sọc"],
    },
    "items_en": {
        "groups": [
            {"slot": "top", "group": "tshirt", "canonical": ["t-shirt"], "synonyms": ["tee"]},
            {"slot": "top", "group": "jacket", "canonical": ["jacket"], "synonyms": ["parka"]},
            {"slot": "bottom", "group": "long_pants", "canonical": ["jeans"], "synonyms": ["slacks"]},
            {"slot": "bottom", "group": "shorts", "canonical": ["shorts"], "synonyms": []},
        ],
        "ambiguous": [{"slot": "top", "phrases": ["shirt"]}],
        "accessories": ["glasses"],
    },
    "colors_en": {
        "groups": [
            {"group": "black", "canonical": ["black"], "synonyms": [], "requires_color_word": []},
            {"group": "white", "canonical": ["white"], "synonyms": ["off-white"], "requires_color_word": []},
            {"group": "blue", "canonical": ["blue"], "synonyms": ["navy blue"], "requires_color_word": []},
            {"group": "red", "canonical": ["red"], "synonyms": ["crimson"], "requires_color_word": []},
        ],
        "ambiguous": ["colorful"],
    },
    "sleeves_parts_en": {
        "sleeves": [
            {"group": "short_sleeve", "canonical": ["short-sleeved"], "synonyms": ["short sleeve"]},
            {"group": "long_sleeve", "canonical": ["long-sleeved"], "synonyms": ["long sleeve"]},
        ],
        "parts": ["hair", "logo", "stripes"],
    },
}


class FakeClient:
    def __init__(self, fn):
        self.fn = fn
        self.n = 0
        self.last = None
        self.responses = NS(create=self.create)

    def create(self, **kw):
        self.n += 1
        self.last = kw
        name = kw["text"]["format"]["name"]
        out = self.fn(name, kw["input"])
        return NS(
            status="completed",
            output=[],
            output_text=json.dumps(out, ensure_ascii=False),
            model=kw["model"],
            incomplete_details=None,
            usage=NS(input_tokens=200, output_tokens=100, input_tokens_details=NS(cached_tokens=0)),
        )


def test_schemas_are_strict_for_vi_and_en():
    def walk(o):
        if isinstance(o, dict):
            if o.get("type") == "object":
                assert o["additionalProperties"] is False
                assert set(o["required"]) == set(o["properties"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for lang in ("vi", "en"):
        for fn in (SCHEMA.items_task, SCHEMA.colors_task, SCHEMA.sleeves_and_parts_task):
            _, _, js = fn(lang)
            walk(js)


def test_build_deduplicates_and_preserves_canonical():
    built = build_lexicon(
        SCHEMA,
        "vi",
        FAKE_ANSWERS["items_vi"],
        FAKE_ANSWERS["colors_vi"],
        FAKE_ANSWERS["sleeves_parts_vi"],
    )
    rows = {r["phrase"]: r for r in csv.DictReader(io.StringIO(built.tsv()), delimiter="\t")}
    assert list(next(iter(rows.values()))) == COLUMNS
    # "balo" chuẩn hoá thành "ba lô" nên không sinh dòng trùng
    assert "ba lô" in rows and "balo" not in rows
    assert rows["áo phông"]["can_replace"] == "1"
    assert rows["áo pull"]["can_replace"] == "0"
    assert rows["da"]["requires_color_word"] == "1"
    assert rows["tóc"]["attr_type"] == "part" and rows["tóc"]["is_ambiguous"] == "1"
    assert built.rules["language"] == "vi"
    assert "color" in built.rules["confusable"]


def test_generate_and_load_directly_in_attr_noise(tmp_path):
    cfg = {
        "schema": str(ROOT / "schema.yaml"),
        "work_dir": "work",
        "out_dir": "output",
        "model": "gpt-4o-mini-2024-07-18",
        "temperature": 0,
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    client = FakeClient(lambda name, _: FAKE_ANSWERS[name])
    gen = LexiconGenerator(cfg_path, client=client)

    est = gen.estimate("all")
    assert est["calls_remaining"] == 6  # 3 calls cho vi + 3 calls cho en

    for lang in ("vi", "en"):
        built = gen.generate_language(lang)
        gen.export(built, tmp_path / "output" / lang)
    assert client.n == 6

    # Chạy lại dùng bộ đệm: 0 lần gọi API
    gen2 = LexiconGenerator(cfg_path, client=FakeClient(lambda *_: 1 / 0))
    assert gen2.estimate("all")["calls_remaining"] == 0
    gen2.generate_language("vi")
    gen2.generate_language("en")

    # Kiểm tra attr_noise đọc trực tiếp đầu ra cho cả vi và en
    sys.path.insert(0, str(ATTR_ROOT))
    attr_noise = pytest.importorskip("attr_noise")

    noiser_vi = attr_noise.AttributeNoise.from_dir(tmp_path / "output" / "vi")
    noisy_vi, edits_vi = noiser_vi.inject("Nam tóc đen mặc áo phông trắng, quần bò đỏ.", seed=0)
    assert noisy_vi.startswith("Nam tóc đen mặc ")
    assert len(edits_vi) == 4

    noiser_en = attr_noise.AttributeNoise.from_dir(tmp_path / "output" / "en")
    noisy_en, edits_en = noiser_en.inject("A woman with black hair wearing a white t-shirt and blue jeans.", seed=0)
    assert "with black hair" in noisy_en
    assert len(edits_en) == 4


def test_cache_survives_cut_line_and_error_handling(tmp_path):
    m = LLM("gpt-4o-mini-2024-07-18", tmp_path / "cache.jsonl", client=FakeClient(lambda *_: {"ok": 1}))
    m.ask("t", "s", "one", {})
    m.ask("t", "s", "two", {})
    raw = m.cache_path.read_bytes()
    m.cache_path.write_bytes(raw[:-5])  # cắt dở dòng cuối

    m2 = LLM("gpt-4o-mini-2024-07-18", tmp_path / "cache.jsonl", client=FakeClient(lambda *_: {"ok": 1}))
    m2.ask("t", "s", "one", {})
    m2.ask("t", "s", "two", {})
    assert m2.calls == 1

    with pytest.raises(LLMFatal):
        m2.map(lambda _: (_ for _ in ()).throw(LLMFatal("fatal")), [1, 2], 1)


def test_env_file_sets_key_without_overriding(tmp_path, monkeypatch):
    env = {"OTHER": "2"}
    monkeypatch.setattr(run.os, "environ", env)
    (tmp_path / ".env").write_text("# comment\nOPENAI_API_KEY = 'abc'\nOTHER=1\nbad line\n", encoding="utf-8")
    run.load_env(tmp_path / ".env")
    run.load_env(tmp_path / "missing")
    assert env == {"OPENAI_API_KEY": "abc", "OTHER": "2"}
