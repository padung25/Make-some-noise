"""Kiểm thử áp bộ sinh nhiễu lên tập dữ liệu (JSON, JSONL, TXT) cho cả tiếng Việt và tiếng Anh."""
import json

import numpy as np

from attr_noise import AttributeNoise, inject_dataset
from attr_noise.scripts import inject_noise


def test_inject_dataset_json_english(tmp_path):
    data = [
        {
            "id": 1,
            "file_path": "img1.jpg",
            "split": "train",
            "captions": [
                "A woman wearing a white t-shirt and dark blue jeans.",
                "A girl in a red jacket and black sneakers.",
            ],
        },
        {
            "id": 2,
            "file_path": "img2.jpg",
            "split": "train",
            "captions": ["A man wearing a yellow hoodie and brown boots."],
        },
        {
            "id": 3,
            "file_path": "img3.jpg",
            "split": "test",
            "captions": ["A man wearing a green coat."],
        },
    ]
    in_path = tmp_path / "en_dataset.json"
    in_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "out_en"
    noiser = AttributeNoise.for_language("en")
    summary = inject_dataset(noiser, in_path, out_dir, ratio=0.7, mode="all", seed=0, split="train")

    assert summary["total_captions"] == 3
    assert summary["actual_noisy"] == 2
    assert summary["total_edits"] > 2
    flags = np.load(out_dir / "flags.npy")
    assert len(flags) == 3 and int((flags == 0).sum()) == 2

    noisy_data = json.loads((out_dir / "noisy.json").read_text(encoding="utf-8"))
    assert noisy_data[2]["captions"] == ["A man wearing a green coat."]
    assert noisy_data[2]["is_clean"] == [1]

    edits_lines = (out_dir / "edits.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(edits_lines) == 2


def test_inject_dataset_jsonl_and_txt_vietnamese(tmp_path):
    rows = [
        {"id": 1, "caption": "Nam mặc áo phông trắng, quần bò đen."},
        {"id": 2, "caption": "Nữ mặc váy đỏ, đi giày thể thao trắng."},
    ]
    jsonl_path = tmp_path / "vi.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    noiser = AttributeNoise.for_language("vi")
    summary = inject_dataset(noiser, jsonl_path, tmp_path / "out_jsonl", ratio=1.0, seed=0)
    assert summary["actual_noisy"] == 2
    out_rows = [json.loads(x) for x in (tmp_path / "out_jsonl" / "noisy.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["is_clean"] == 0 and r["caption"] != r["caption_clean"] for r in out_rows)

    txt_path = tmp_path / "vi.txt"
    txt_path.write_text("Mặc áo khoác đen.\nĐội mũ bảo hiểm xanh dương.\n", encoding="utf-8")
    summary_txt = inject_dataset(noiser, txt_path, tmp_path / "out_txt", ratio=0.5, seed=1)
    assert summary_txt["total_captions"] == 2 and summary_txt["actual_noisy"] == 1


def test_cli_defaults(tmp_path):
    source = tmp_path / "data.json"
    rows = [
        {"split": "train", "captions": ["Mặc áo phông trắng."] * 5},
        {"split": "test", "caption": "Mặc áo phông đen."},
    ]
    source.write_text(json.dumps(rows), encoding="utf-8")
    out = tmp_path / "out"
    inject_noise.main(["--input", str(source), "--output", str(out)])

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["language"] == "vi"
    assert summary["total_captions"] == 5
    assert summary["actual_noisy"] == 1
    assert summary["mode"] == "k" and summary["k"] == 1
    assert summary["total_edits"] == 1
    result = json.loads((out / "noisy.json").read_text(encoding="utf-8"))
    assert result[0]["captions_clean"] == rows[0]["captions"]
    assert result[1]["caption"] == rows[1]["caption"]


def test_cli_inject_noise_smoke(tmp_path):
    txt_path = tmp_path / "caps.txt"
    txt_path.write_text("A man wearing a black jacket and white sneakers.\n", encoding="utf-8")
    out_dir = tmp_path / "cli_out"
    code = inject_noise.main([
        "--input", str(txt_path),
        "--output", str(out_dir),
        "--lang", "en",
        "--ratio", "1.0",
        "--families", "color",
        "--seed", "0",
    ])
    assert code == 0
    assert (out_dir / "noisy.txt").exists()
    log = json.loads((out_dir / "edits.jsonl").read_text(encoding="utf-8"))
    assert len(log["edits"]) == 1
    assert log["edits"][0]["old"] in ("black", "white")
