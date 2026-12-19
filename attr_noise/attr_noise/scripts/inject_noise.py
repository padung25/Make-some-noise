"""Thay một thuộc tính trong mỗi caption được chọn từ file JSON, JSONL hoặc TXT."""
import argparse
import json

from attr_noise import FAMILIES, AttributeNoise, inject_dataset


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="File dữ liệu đầu vào")
    parser.add_argument("--output", required=True, help="Thư mục lưu kết quả")
    parser.add_argument("--lang", choices=["vi", "en"], default="vi")
    parser.add_argument("--ratio", type=float, default=0.2, help="Tỷ lệ caption cần sửa (mặc định 0.2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--lexicon-dir", help="Dùng từ điển riêng thay cho từ điển theo --lang")
    args = parser.parse_args(argv)

    if args.lexicon_dir:
        noiser = AttributeNoise.from_dir(args.lexicon_dir)
    else:
        noiser = AttributeNoise.for_language(args.lang)

    summary = inject_dataset(
        noiser, args.input, args.output,
        ratio=args.ratio, seed=args.seed, families=tuple(args.families),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
