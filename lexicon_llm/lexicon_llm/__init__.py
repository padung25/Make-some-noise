"""Tạo từ điển thuộc tính theo ngôn ngữ (zero-shot, không phụ thuộc dataset) cho attr_noise bằng LLM.

Chỉ cần 3 lần gọi LLM cho mỗi ngôn ngữ (vi / en) để sinh bộ từ điển gồm `lexicon.tsv` và `rules.yaml`:
- schema.py  đọc schema.yaml, dựng prompt và JSON schema cho 3 tác vụ (items, colors, sleeves_and_parts)
- llm.py     gọi OpenAI kèm bộ đệm JSONL theo hash
- build.py   chuẩn hoá, lọc trùng, kiểm tra can_replace và xuất lexicon.tsv + rules.yaml
- run.py     dòng lệnh: python -m lexicon_llm.run {estimate, generate} --lang {vi, en, all}
"""
__version__ = "1.0.0"
