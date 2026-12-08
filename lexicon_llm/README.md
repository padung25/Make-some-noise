# lexicon_llm – Sinh từ điển thuộc tính theo ngôn ngữ bằng LLM (Zero-shot)

Tạo bộ từ điển chuẩn cho `attr_noise` (`lexicon.tsv` + `rules.yaml`) cho bất kỳ ngôn ngữ nào (mặc định hỗ trợ **`vi`** và **`en`**) **mà không cần đọc bất kỳ bộ dữ liệu nào**.

- Chỉ tốn **3 lần gọi LLM cho mỗi ngôn ngữ** (`items`, `colors`, `sleeves_parts`) ≈ **< \$0.01 USD**.
- Mọi câu trả lời được lưu bộ đệm trong `runs/zero_shot/llm_cache.jsonl` theo SHA-256 — chạy lại không tốn thêm phí.
- Tự động đánh dấu `can_replace = 1` cho 1–3 từ phổ thông nhất mỗi nhóm và xuất kèm bảng `confusable` vào `rules.yaml`.

## Mã nguồn

| File | Việc |
|---|---|
| `schema.yaml` | Khung nhóm thuộc tính dùng chung, cặp `confusable`, và luật ngôn ngữ (`vi`, `en`) |
| `schema.py` | Dựng prompt và JSON schema chặt (`strict: true`) cho 3 tác vụ zero-shot |
| `llm.py` | Gọi OpenAI API kèm bộ đệm JSONL và tính chi phí |
| `build.py` | Chuẩn hoá, khử trùng lặp, kiểm tra `can_replace` và tạo `lexicon.tsv` + `rules.yaml` |
| `run.py` | Dòng lệnh `estimate` và `generate` |

## Chạy

Sao chép `.env.example` thành `.env` và điền `OPENAI_API_KEY=...` (hoặc đặt biến môi trường).

```bash
# Ước tính số lần gọi & chi phí (không gọi API)
python -m lexicon_llm.run estimate --lang all

# Sinh từ điển cho tiếng Việt, tiếng Anh, hoặc cả hai
python -m lexicon_llm.run generate --lang vi
python -m lexicon_llm.run generate --lang en
python -m lexicon_llm.run generate --lang all

# Hoặc ghi thẳng vào thư mục từ điển tích hợp của attr_noise
python -m lexicon_llm.run generate --lang vi --out ../attr_noise/attr_noise/lexicons/vi
```

## Dùng đầu ra trong `attr_noise`

```python
from attr_noise import AttributeNoise

noiser = AttributeNoise.from_dir("../lexicon_llm/output/vi")
```

## Kiểm thử

```bash
pytest -q tests
```
