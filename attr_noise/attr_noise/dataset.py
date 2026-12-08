"""Áp bộ sinh nhiễu lên bất kỳ tập dữ liệu caption nào (JSON list, JSONL, hoặc TXT).

Mỗi caption được xử lý độc lập: không giả định 2 caption/ảnh, không ràng buộc min_slots hay max_per_image.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from attr_noise.noise import FAMILIES, AttributeNoise


def _detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return "txt"
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    raise ValueError(f"Định dạng chưa hỗ trợ: {path.suffix} (hỗ trợ .json, .jsonl, .txt)")


def _iter_slots(records, fmt: str, split: str | None):
    """Duyệt mọi caption mục tiêu: trả (key, caption, getter_setter_info)."""
    items = []
    if fmt == "txt":
        for idx, cap in enumerate(records):
            items.append((f"line#{idx}", cap, ("txt", idx, 0)))
        return items

    for e_idx, entry in enumerate(records):
        if split and "split" in entry and entry["split"] != split:
            continue
        if "captions" in entry and isinstance(entry["captions"], list):
            prefix = entry.get("file_path") or entry.get("id") or str(e_idx)
            for c_idx, cap in enumerate(entry["captions"]):
                items.append((f"{prefix}#{c_idx}", cap, ("captions", e_idx, c_idx)))
        elif "caption" in entry and isinstance(entry["caption"], str):
            prefix = entry.get("file_path") or entry.get("id") or str(e_idx)
            items.append((f"{prefix}#0", entry["caption"], ("caption", e_idx, 0)))
    return items


def inject_dataset(
    noiser: AttributeNoise,
    input_path: str | Path,
    output_dir: str | Path,
    *,
    ratio: float = 0.2,
    families: tuple[str, ...] = FAMILIES,
    mode: str = "all",
    noise_prob: float = 1.0,
    k: int | None = None,
    seed: int = 0,
    split: str | None = "train",
) -> dict:
    """Sinh nhiễu cho tỷ lệ `ratio` caption trong tập dữ liệu và ghi ra `output_dir`.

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
    fmt = _detect_format(in_path)

    if fmt == "txt":
        records = in_path.read_text(encoding="utf-8").splitlines()
    elif fmt == "jsonl":
        records = [json.loads(line) for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        records = json.loads(in_path.read_text(encoding="utf-8"))

    slots = _iter_slots(records, fmt, split)
    total = len(slots)
    target = int(ratio * total)

    # 1. Thử sinh nhiễu độc lập cho từng caption để biết những caption nào sửa được
    generated = {}
    editable_indices = []
    for idx, (uid, cap, _) in enumerate(slots):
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
            editable_indices.append(idx)

    # 2. Rút ngẫu nhiên đúng target caption (hoặc toàn bộ editable nếu ít hơn target)
    rng = np.random.default_rng(int(seed))
    n_pick = min(target, len(editable_indices))
    picked_order = rng.permutation(len(editable_indices))[:n_pick]
    chosen_set = {editable_indices[int(i)] for i in picked_order}

    # 3. Ghi bản sao dữ liệu đã thêm nhiễu
    out_records = copy.deepcopy(records)
    if fmt in ("json", "jsonl"):
        for entry in out_records:
            if "captions" in entry and isinstance(entry["captions"], list):
                entry["captions_clean"] = list(entry["captions"])
                entry["is_clean"] = [1] * len(entry["captions"])
            elif "caption" in entry and isinstance(entry["caption"], str):
                entry["caption_clean"] = entry["caption"]
                entry["is_clean"] = 1

    flags = np.ones(total, dtype=np.uint8)
    edit_logs = []
    total_edits = 0
    for idx, (uid, cap, loc) in enumerate(slots):
        if idx not in chosen_set:
            continue
        noisy, edits = generated[idx]
        flags[idx] = 0
        total_edits += len(edits)
        kind, e_idx, c_idx = loc
        if kind == "txt":
            out_records[e_idx] = noisy
        elif kind == "captions":
            out_records[e_idx]["captions"][c_idx] = noisy
            out_records[e_idx]["is_clean"][c_idx] = 0
        else:
            out_records[e_idx]["caption"] = noisy
            out_records[e_idx]["is_clean"] = 0

        edit_logs.append({
            "index": idx,
            "uid": uid,
            "caption_clean": cap,
            "caption_noisy": noisy,
            "edits": [e.to_dict() for e in edits],
        })

    out_data_path = out_dir / f"noisy.{fmt}"
    if fmt == "txt":
        out_data_path.write_text("\n".join(out_records) + ("\n" if out_records else ""), encoding="utf-8")
    elif fmt == "jsonl":
        lines = [json.dumps(r, ensure_ascii=False) for r in out_records]
        out_data_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    else:
        out_data_path.write_text(json.dumps(out_records, ensure_ascii=False, indent=1), encoding="utf-8")

    np.save(out_dir / "flags.npy", flags)
    with open(out_dir / "edits.jsonl", "w", encoding="utf-8") as f:
        for log in edit_logs:
            f.write(json.dumps(log, ensure_ascii=False) + "\n")

    summary = {
        "language": noiser.lexicon.language,
        "input": str(in_path),
        "output_data": str(out_data_path),
        "total_captions": total,
        "editable_captions": len(editable_indices),
        "target_noisy": target,
        "actual_noisy": len(chosen_set),
        "total_edits": total_edits,
        "avg_edits_per_noisy": round(total_edits / len(chosen_set), 2) if chosen_set else 0.0,
        "ratio": ratio,
        "families": list(families),
        "mode": mode,
        "noise_prob": noise_prob,
        "k": k,
        "seed": seed,
        "split": split,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
