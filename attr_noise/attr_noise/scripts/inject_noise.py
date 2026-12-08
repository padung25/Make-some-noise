"""Dòng lệnh sinh nhiễu thuộc tính cho bất kỳ tập dữ liệu tiếng Việt hoặc tiếng Anh nào.

    python -m attr_noise.scripts.inject_noise --input data.json --output out_vi --lang vi --ratio 0.2
    python -m attr_noise.scripts.inject_noise --input data.json --output out_en --lang en --ratio 0.2
    python -m attr_noise.scripts.inject_noise --config configs/example_vi.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from attr_noise.dataset import inject_dataset
from attr_noise.noise import AttributeNoise


def _resolve(base_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="file cấu hình YAML (tùy chọn)")
    parser.add_argument("--input", default=None, help="file dữ liệu vào (.json, .jsonl, .txt)")
    parser.add_argument("--output", default=None, help="thư mục đầu ra")
    parser.add_argument("--lang", default=None, help="ngôn ngữ từ điển tích hợp (vi | en)")
    parser.add_argument("--lexicon-dir", default=None, help="thư mục từ điển tuỳ chỉnh (chứa lexicon.tsv + rules.yaml)")
    parser.add_argument("--ratio", type=float, default=None, help="tỷ lệ caption nhiễu trong [0, 1]")
    parser.add_argument("--families", nargs="+", choices=["color", "type"], default=None)
    parser.add_argument("--mode", choices=["all", "prob", "k"], default=None)
    parser.add_argument("--noise-prob", type=float, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--split", default=None, help="chỉ áp lên split này nếu dữ liệu có trường split (bỏ trống = tất cả)")
    args = parser.parse_args(argv)

    cfg = {}
    base_dir = Path.cwd()
    if args.config:
        cfg_path = Path(args.config).resolve()
        base_dir = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    raw_input = args.input or cfg.get("input")
    raw_output = args.output or cfg.get("output")
    if not raw_input or not raw_output:
        parser.error("Cần truyền --input và --output (hoặc khai báo trong --config)")

    in_path = _resolve(base_dir, raw_input) if args.config and not args.input else Path(raw_input)
    out_dir = _resolve(base_dir, raw_output) if args.config and not args.output else Path(raw_output)

    lexicon_dir = args.lexicon_dir or cfg.get("lexicon_dir")
    if lexicon_dir:
        lex_path = _resolve(base_dir, lexicon_dir) if args.config and not args.lexicon_dir else Path(lexicon_dir)
        noiser = AttributeNoise.from_dir(lex_path)
    else:
        lang = args.lang or cfg.get("lang", "vi")
        noiser = AttributeNoise.for_language(lang)

    ratio = args.ratio if args.ratio is not None else float(cfg.get("ratio", 0.2))
    families = tuple(args.families or cfg.get("families") or ("color", "type"))
    mode = args.mode or cfg.get("mode", "all")
    noise_prob = args.noise_prob if args.noise_prob is not None else float(cfg.get("noise_prob", 1.0))
    k = args.k if args.k is not None else cfg.get("k")
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    split = args.split if args.split is not None else cfg.get("split", "train")

    summary = inject_dataset(
        noiser,
        in_path,
        out_dir,
        ratio=ratio,
        families=families,
        mode=mode,
        noise_prob=noise_prob,
        k=k,
        seed=seed,
        split=split or None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
