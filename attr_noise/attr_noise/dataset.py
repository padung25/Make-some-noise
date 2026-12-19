"""Sinh nhiễu cho các caption trong file JSON, JSONL hoặc TXT."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from attr_noise.noise import FAMILIES, AttributeNoise


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prepare_slots(records, fmt: str, split: str | None):
    """Lưu bản gốc và liệt kê (uid, caption, chỉ số bản ghi, chỉ số caption) cần xét."""
    if fmt == "txt":
        return [(f"line#{i}", cap, i, None) for i, cap in enumerate(records)]

    slots = []
    for i, entry in enumerate(records):
        prefix = entry.get("file_path") or entry.get("id") or str(i)
        selected = not split or "split" not in entry or entry["split"] == split
        if isinstance(entry.get("captions"), list):
            entry["captions_clean"] = entry["captions"].copy()
            entry["is_clean"] = [1] * len(entry["captions"])
            if selected:
                for j, cap in enumerate(entry["captions"]):
                    slots.append((f"{prefix}#{j}", cap, i, j))
        elif isinstance(entry.get("caption"), str):
            entry["caption_clean"] = entry["caption"]
            entry["is_clean"] = 1
            if selected:
                slots.append((f"{prefix}#0", entry["caption"], i, None))
    return slots


def inject_dataset(
    noiser: AttributeNoise,
    input_path: str | Path,
    output_dir: str | Path,
    *,
    ratio: float = 0.2,
    families: tuple[str, ...] = FAMILIES,
    mode: str = "k",
    noise_prob: float = 1.0,
    k: int | None = 1,
    seed: int = 0,
    split: str | None = "train",
) -> dict:
    """Sinh nhiễu cho tỷ lệ `ratio` caption, mặc định mỗi caption đổi một thuộc tính.

    Đầu ra trong `output_dir`:
    - file dữ liệu nhiễu cùng định dạng với đầu vào (`noisy.{json|jsonl|txt}`);
    - `flags.npy`: uint8 (1 = sạch, 0 = nhiễu) đúng thứ tự các caption mục tiêu;
    - `edits.jsonl`: mỗi caption nhiễu một dòng ghi `uid`, `caption_clean`, `caption_noisy`, `edits`;
    - `summary.json`: thống kê số lượng caption, số chỗ sửa và tham số chạy.
    """
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("ratio phải nằm trong [0, 1]")

    in_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = in_path.suffix.lower().lstrip(".")
    if fmt not in ("txt", "jsonl", "json"):
        raise ValueError(f"Định dạng chưa hỗ trợ: {in_path.suffix} (hỗ trợ .json, .jsonl, .txt)")

    text = in_path.read_text(encoding="utf-8")
    if fmt == "txt":
        records = text.splitlines()
    elif fmt == "jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        records = json.loads(text)

    slots = _prepare_slots(records, fmt, split)
    total = len(slots)
    target = int(ratio * total)

    generated = {}
    for idx, (uid, cap, _, _) in enumerate(slots):
        noisy, edits = noiser.inject(
            cap,
            families=families,
            mode=mode,
            noise_prob=noise_prob,
            k=k,
            seed=seed,
            uid=uid,
        )
        if edits:
            generated[idx] = (noisy, edits)

    rng = np.random.default_rng(int(seed))
    shuffled = rng.permutation(list(generated)).tolist()
    chosen = sorted(shuffled[:target])

    flags = np.ones(total, dtype=np.uint8)
    edit_logs = []
    total_edits = 0
    for idx in chosen:
        uid, cap, i, j = slots[idx]
        noisy, edits = generated[idx]
        flags[idx] = 0
        total_edits += len(edits)
        if fmt == "txt":
            records[i] = noisy
        elif j is None:
            records[i]["caption"] = noisy
            records[i]["is_clean"] = 0
        else:
            records[i]["captions"][j] = noisy
            records[i]["is_clean"][j] = 0

        edit_logs.append({
            "index": idx,
            "uid": uid,
            "caption_clean": cap,
            "caption_noisy": noisy,
            "edits": [e.to_dict() for e in edits],
        })

    out_data_path = out_dir / f"noisy.{fmt}"
    if fmt == "txt":
        out_data_path.write_text("".join(line + "\n" for line in records), encoding="utf-8")
    elif fmt == "jsonl":
        _write_jsonl(out_data_path, records)
    else:
        out_data_path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")

    np.save(out_dir / "flags.npy", flags)
    _write_jsonl(out_dir / "edits.jsonl", edit_logs)

    summary = {
        "language": noiser.lexicon.language,
        "input": str(in_path),
        "output_data": str(out_data_path),
        "total_captions": total,
        "editable_captions": len(generated),
        "target_noisy": target,
        "actual_noisy": len(chosen),
        "total_edits": total_edits,
        "avg_edits_per_noisy": round(total_edits / len(chosen), 2) if chosen else 0.0,
        "ratio": ratio,
        "families": list(families),
        "mode": mode,
        "noise_prob": noise_prob,
        "k": k if mode == "k" else None,
        "seed": seed,
        "split": split,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
