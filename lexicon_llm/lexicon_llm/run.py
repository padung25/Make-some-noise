"""Dòng lệnh tạo từ điển ngôn ngữ zero-shot (không phụ thuộc dataset). Chạy trong thư mục lexicon_llm/:

    python -m lexicon_llm.run estimate --lang all         # ước tính số lần gọi (3/ngôn ngữ) và chi phí
    python -m lexicon_llm.run generate --lang vi          # sinh output/vi/lexicon.tsv + rules.yaml
    python -m lexicon_llm.run generate --lang en          # sinh output/en/lexicon.tsv + rules.yaml
    python -m lexicon_llm.run generate --lang all         # sinh cả vi và en
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

from lexicon_llm import __version__
from lexicon_llm.build import BuiltLexicon, build_lexicon
from lexicon_llm.llm import LLM, LLMError, price
from lexicon_llm.schema import Schema


def sha(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def load_env(path: Path) -> None:
    """Đọc KEY=VALUE từ file .env (nếu có) vào biến môi trường; không ghi đè biến đã có."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k.strip() and not k.startswith("#"):
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


class LexiconGenerator:
    """Quản lý cấu hình, bộ đệm LLM và xuất từ điển theo ngôn ngữ."""

    def __init__(self, config_path, client=None):
        self.root = Path(config_path).resolve().parent
        self.cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.schema_path = self.root / self.cfg["schema"]
        self.schema = Schema(self.schema_path)
        self.work = self.root / self.cfg["work_dir"]
        self.llm = LLM(
            self.cfg["model"],
            self.work / "llm_cache.jsonl",
            self.cfg["temperature"],
            max_output_tokens=4000,
            client=client,
        )

    def target_languages(self, lang: str) -> list[str]:
        if lang == "all":
            return list(self.schema.languages)
        self.schema.language_config(lang)
        return [lang]

    def estimate(self, lang: str) -> dict:
        langs = self.target_languages(lang)
        todo = 0
        est_in = 0.0
        for code in langs:
            for name, fn in (
                ("items", self.schema.items_task),
                ("colors", self.schema.colors_task),
                ("sleeves_parts", self.schema.sleeves_and_parts_task),
            ):
                system, user, js = fn(code)
                if not self.llm.cached(f"{name}_{code}", system, user, js):
                    todo += 1
                    est_in += (len(system) + len(user) + len(json.dumps(js))) / 3
        est_out = todo * 1500
        p = price(self.cfg["model"])
        cost_usd = round((est_in * p[0] + est_out * p[2]) / 1e6, 4) if p else "unknown"
        return {
            "languages": langs,
            "calls_remaining": todo,
            "estimated_input_tokens": int(est_in),
            "estimated_output_tokens": int(est_out),
            "estimated_cost_usd": cost_usd,
        }

    def generate_language(self, lang: str) -> BuiltLexicon:
        sys_i, usr_i, js_i = self.schema.items_task(lang)
        items_out = self.llm.ask(f"items_{lang}", sys_i, usr_i, js_i)

        sys_c, usr_c, js_c = self.schema.colors_task(lang)
        colors_out = self.llm.ask(f"colors_{lang}", sys_c, usr_c, js_c)

        sys_e, usr_e, js_e = self.schema.sleeves_and_parts_task(lang)
        extra_out = self.llm.ask(f"sleeves_parts_{lang}", sys_e, usr_e, js_e)

        return build_lexicon(self.schema, lang, items_out, colors_out, extra_out)

    def export(self, built: BuiltLexicon, out_dir: Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        tsv_text = built.tsv()
        rules_text = yaml.safe_dump(built.rules, allow_unicode=True, sort_keys=False)
        write_text(out_dir / "lexicon.tsv", tsv_text)
        write_text(out_dir / "rules.yaml", rules_text)

        manifest = {
            "version": __version__,
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "model": self.cfg["model"],
            "temperature": self.cfg["temperature"],
            "language": built.lang,
            "summary": built.summary(),
            "sha256": {
                "schema": sha(self.schema_path.read_bytes()),
                "lexicon.tsv": sha(tsv_text),
                "rules.yaml": sha(rules_text),
            },
        }
        write_text(out_dir / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        return manifest


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["estimate", "generate"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--lang", default="all", help="vi | en | all")
    parser.add_argument("--out", default=None, help="ghi đè thư mục đầu ra (chỉ dùng khi --lang là một ngôn ngữ)")
    args = parser.parse_args(argv)
    load_env(Path(args.config).resolve().parent / ".env")

    try:
        gen = LexiconGenerator(args.config)
        if args.cmd == "estimate":
            print(json.dumps(gen.estimate(args.lang), ensure_ascii=False, indent=1))
            return 0

        langs = gen.target_languages(args.lang)
        if args.out and len(langs) > 1:
            raise LLMError("--out chỉ dùng khi --lang là một ngôn ngữ duy nhất")

        for lang in langs:
            built = gen.generate_language(lang)
            out_dir = Path(args.out).resolve() if args.out else (gen.root / gen.cfg["out_dir"] / lang)
            manifest = gen.export(built, out_dir)
            print(json.dumps(manifest["summary"], ensure_ascii=False, indent=1))
            print(f"xong: {out_dir} | gọi thật {gen.llm.calls} | {gen.llm.cost_text()}")
    except (LLMError, ValueError) as ex:
        print("LỖI:", ex)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
