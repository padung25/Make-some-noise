# attr_noise – Bộ sinh nhiễu thuộc tính độc lập bộ dữ liệu (`vi` & `en`)

Bóc tách thuộc tính (màu sắc, loại trang phục, độ dài tay áo) trong một caption mô tả người và thay thế bằng cụm thuộc **nhóm đồng nghĩa khác**, giữ nguyên từng ký tự ngoài đoạn sửa.

- **Độc lập bộ dữ liệu:** Xử lý từng caption độc lập — không cần 2 caption/ảnh (`sibling`), không phụ thuộc cấu trúc VN3K, chạy được trên VN3K, CUHK-PEDES, ICFG-PEDES, RSTPReid hoặc bất kỳ danh sách câu nào (`.json`, `.jsonl`, `.txt`).
- **Hỗ trợ sẵn `vi` và `en`:** Tích hợp sẵn bộ từ điển `lexicons/vi/` và `lexicons/en/` (hoặc nạp từ điển do `lexicon_llm` sinh ra qua `from_dir()`).
- **Hai điểm tối ưu tích hợp:**
  1. `can_replace`: nhận diện rộng mọi từ đồng nghĩa, nhưng chỉ thay bằng 1–3 cụm phổ thông nhất của nhóm để tránh lộ từ hiếm.
  2. `confusable`: tránh đổi giữa các cặp dễ nhầm về mặt thị giác (`black ↔ gray`, `red ↔ pink`, `jacket ↔ hoodie`, `slippers ↔ sandals`, `sneakers ↔ dress_shoes`).

## Cài đặt

```bash
pip install -e .
```

## Dùng trong Python

```python
from attr_noise import AttributeNoise

# Tiếng Việt
noiser_vi = AttributeNoise.for_language("vi")
noisy, edits = noiser_vi.inject(
    "Người phụ nữ mặc áo phông cộc tay màu trắng, quần bò xanh nước biển, đeo ba lô đen.",
    families=("color", "type"),  # ("color",), ("type",), hoặc cả hai
    seed=0,
)

# Tiếng Anh
noiser_en = AttributeNoise.for_language("en")
noisy_en, edits_en = noiser_en.inject(
    "A woman wearing a white short-sleeved t-shirt, dark blue jeans, and black sneakers.",
    mode="k",
    k=2,
    seed=0,
)

# Dùng từ điển tuỳ chỉnh (ví dụ đầu ra của lexicon_llm)
custom = AttributeNoise.from_dir("../lexicon_llm/output/vi")
```

## Chạy trên cả tập dữ liệu

```bash
# Tiếng Việt, tỷ lệ mặc định 20%, seed 0
python -m attr_noise.scripts.inject_noise --input dataset.json --output out_vi

# Dùng từ điển riêng và chỉ đổi màu
python -m attr_noise.scripts.inject_noise --input dataset.json --output out_color --lexicon-dir ../lexicon_llm/output/vi --families color
```

Nếu bản ghi có trường `split`, lệnh chỉ sửa bản ghi `train`. Mỗi caption được chọn sẽ đổi ngẫu nhiên **một thuộc tính** hợp lệ. Dùng `--lang en` cho tiếng Anh, `--ratio` để đổi tỷ lệ caption và `--seed` để đổi kết quả lấy mẫu.

Trong Python, `inject()` và `inject_dataset()` mặc định dùng `mode="k", k=1`. Tăng `k` để sửa nhiều thuộc tính, dùng `mode="all"` để sửa tất cả hoặc `mode="prob", noise_prob=0.5` để mỗi thuộc tính có 50% cơ hội được sửa. Đặt `split=None` trong `inject_dataset()` để xét mọi bản ghi.

```python
from attr_noise import AttributeNoise, inject_dataset

noiser = AttributeNoise.for_language("vi")
inject_dataset(noiser, "dataset.json", "out_k2", mode="k", k=2, split="train")
```

Đầu ra trong thư mục `--output`:
- `noisy.{json|jsonl|txt}`: dữ liệu sau khi thêm nhiễu (giữ nguyên định dạng vào; với JSON/JSONL thêm `captions_clean` và `is_clean`).
- `flags.npy`: mảng `uint8` (`1` = sạch, `0` = nhiễu) đúng thứ tự caption mục tiêu.
- `edits.jsonl`: log chi tiết từng caption nhiễu (`caption_clean`, `caption_noisy`, `edits`).
- `summary.json`: thống kê số lượng và tham số chạy.

## Định dạng từ điển (2 file)

Mỗi thư mục từ điển gồm:
1. `lexicon.tsv` (6 cột): `phrase`, `attr_type` (`top | bottom | footwear | bag | hat | accessory | sleeve | color | part`), `group`, `is_ambiguous`, `can_replace`, `requires_color_word`.
2. `rules.yaml`: cấu hình ngôn ngữ (`color_position`, `sleeve_position`, `color_modifier_position`, `color_markers`, `color_bridges`, `color_modifiers`, `color_stop_words`, `negation_words`, `spelling_variants`) và danh sách `confusable`.
