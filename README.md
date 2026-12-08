# Make-some-noise: Cơ chế sinh nhiễu mức thuộc tính cho bài toán Tìm người bằng mô tả (TBPS)

Bộ công cụ sinh **nhiễu thuộc tính trên văn bản** (màu sắc, loại trang phục, độ dài tay áo) **độc lập hoàn toàn với bộ dữ liệu** và **hỗ trợ sẵn Tiếng Việt (`vi`) lẫn Tiếng Anh (`en`)**. Áp dụng trực tiếp cho VN3K, CUHK-PEDES, ICFG-PEDES, RSTPReid hoặc bất kỳ câu mô tả người nào mà không cần huấn luyện lại hay gọi LLM theo từng caption.

---

## Mục lục

- [Phần I — Hướng dẫn sử dụng Repository](#phần-i--hướng-dẫn-sử-dụng-repository)
  - [1. Tổng quan & Đặc điểm chính](#1-tổng-quan--đặc-điểm-chính)
  - [2. Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
  - [3. Cài đặt môi trường](#3-cài-đặt-môi-trường)
  - [4. Hướng dẫn chạy nhanh](#4-hướng-dẫn-chạy-nhanh)
  - [5. Kiểm thử tự động](#5-kiểm-thử-tự-động)
- [Phần II — Chi tiết cơ chế hoạt động](#phần-ii--chi-tiết-cơ-chế-hoạt-động)
  - [1. Tổng quan kiến trúc 2 giai đoạn](#1-tổng-quan-kiến-trúc-2-giai-đoạn)
  - [2. Cơ sở khung thuộc tính (`schema.yaml`) & Định dạng từ điển 2 file](#2-cơ-sở-khung-thuộc-tính-schemayaml--định-dạng-từ-điển-2-file)
  - [3. Giai đoạn 1 — Sinh từ điển ngôn ngữ zero-shot (`lexicon_llm/`)](#3-giai-đoạn-1--sinh-từ-điển-ngôn-ngữ-zero-shot-lexicon_llm)
  - [4. Giai đoạn 2 — Bóc tách & Tiêm nhiễu trên caption (`attr_noise/`)](#4-giai-đoạn-2--bóc-tách--tiêm-nhiễu-trên-caption-attr_noise)
  - [5. Truy vết từng bước trên caption thật (Tiếng Việt & Tiếng Anh)](#5-truy-vết-từng-bước-trên-caption-thật-tiếng-việt--tiếng-anh)
  - [6. Kết quả thực nghiệm kiểm chứng & Mở rộng](#6-kết-quả-thực-nghiệm-kiểm-chứng--mở-rộng)

---

# Phần I — Hướng dẫn sử dụng Repository

## 1. Tổng quan & Đặc điểm chính

Repository tách bạch hoàn toàn việc **tạo từ điển ngôn ngữ** và việc **tiêm nhiễu trên dữ liệu** thành 2 gói độc lập:

1. **`lexicon_llm/` (Giai đoạn 1 — Offline, chạy 1 lần cho mỗi ngôn ngữ):**
   Gọi LLM **zero-shot theo ngôn ngữ** (chỉ **3 lần gọi / ngôn ngữ**, chi phí **< 0.01 USD**, **không đọc dataset**) dựa trên khung thuộc tính cố định trong `schema.yaml` để sinh bộ từ điển gồm `lexicon.tsv` và `rules.yaml`.
2. **`attr_noise/` (Giai đoạn 2 — Chạy nhanh, miễn phí API, tái lập 100%):**
   Đọc bộ từ điển ngôn ngữ (đã tích hợp sẵn `vi` và `en`, hoặc nạp từ điển do `lexicon_llm` sinh ra), bóc tách thuộc tính hợp lệ trên từng caption và thay sang cụm thuộc **nhóm đồng nghĩa khác**:
   - **Tối ưu 1 (`can_replace`):** nhận diện rộng mọi biến thể đồng nghĩa, nhưng khi thay thế chỉ chọn 1–3 cụm phổ thông nhất mỗi nhóm để tránh lộ từ hiếm (*text-only shortcut*).
   - **Tối ưu 2 (`confusable`):** loại trừ các cặp gần nhau về thị giác (`black ↔ gray`, `red ↔ pink`, `jacket ↔ hoodie`, `slippers ↔ sandals`...) theo mã nhóm mà không cần 2 caption/ảnh (`sibling`).
   - Thay trực tiếp trên `char_span` của câu gốc, **giữ nguyên 100% ký tự ngoài đoạn sửa** và giữ kiểu chữ HOA/thường.

## 2. Cấu trúc thư mục

```text
Make-some-noise/
├── README.md                          # Tài liệu hướng dẫn & giải thích chi tiết cơ chế
├── .gitignore                         # Bỏ qua .env, .venv, cache, output tạm
│
├── lexicon_llm/                       # Giai đoạn 1: Sinh từ điển ngôn ngữ zero-shot bằng LLM
│   ├── README.md                      # Hướng dẫn chi tiết gói lexicon_llm
│   ├── schema.yaml                    # Khung nhóm thuộc tính, cặp confusable và luật ngôn ngữ (vi, en)
│   ├── config.yaml                    # Model LLM, thư mục cache và thư mục xuất từ điển
│   ├── requirements.txt               # openai, PyYAML, pytest
│   ├── .env.example                   # Mẫu khai báo OPENAI_API_KEY
│   ├── runs/zero_shot/                # Chứa llm_cache.jsonl (bộ đệm theo SHA-256)
│   ├── lexicon_llm/
│   │   ├── schema.py                  # Dựng prompt + JSON Schema chặt (strict: true) cho 3 tác vụ
│   │   ├── llm.py                     # Gọi OpenAI API, quản lý cache JSONL và tính chi phí
│   │   ├── build.py                   # Chuẩn hoá, khử trùng lặp, kiểm tra can_replace → xuất tsv + rules
│   │   └── run.py                     # CLI: estimate / generate
│   └── tests/test_lexicon_llm.py      # Kiểm thử offline bằng FakeClient
│
├── attr_noise/                        # Giai đoạn 2: Bộ bóc tách & sinh nhiễu độc lập dataset
│   ├── README.md                      # Hướng dẫn chi tiết gói attr_noise
│   ├── pyproject.toml                 # Khai báo package attr-noise (numpy, PyYAML)
│   ├── configs/                       # File cấu hình mẫu YAML cho CLI (tuỳ chọn)
│   │   ├── example_vi.yaml
│   │   └── example_en.yaml
│   ├── attr_noise/
│   │   ├── __init__.py                # Export API công khai
│   │   ├── lexicons/                  # Từ điển ngôn ngữ tích hợp sẵn
│   │   │   ├── vi/ (lexicon.tsv, rules.yaml)
│   │   │   └── en/ (lexicon.tsv, rules.yaml)
│   │   ├── text_norm.py               # Chuẩn hoá chữ & tách token kèm char_span + clause
│   │   ├── lexicon.py                 # Khớp cụm dài nhất, gắn màu/tay áo, lọc 6 loại lỗi
│   │   ├── noise.py                   # Rút giá trị thay (can_replace + confusable) & viết lại câu
│   │   ├── dataset.py                 # Áp lên tập dữ liệu (.json, .jsonl, .txt) và xuất flags/log
│   │   └── scripts/inject_noise.py    # CLI chạy cho cả tập dữ liệu
│   └── tests/                         # Kiểm thử cho vi, en và dataset
│       ├── test_vi.py
│       ├── test_en.py
│       └── test_dataset.py
│
└── legacy/                            # Lưu trữ dữ liệu, baseline, tài liệu & notebook của kiến trúc VN3K cũ
```

## 3. Cài đặt môi trường

Yêu cầu Python `>= 3.10`.

```bash
# 1. Cài gói attr_noise (chỉ cần numpy và PyYAML — đủ để chạy ngay với từ điển vi & en tích hợp sẵn)
cd attr_noise
pip install -e .
```

Nếu muốn tự chạy `lexicon_llm` để sinh lại hoặc tạo thêm từ điển cho ngôn ngữ mới:

```bash
# 2. Cài gói lexicon_llm
cd lexicon_llm
pip install -r requirements.txt

# Sao chép .env.example thành .env và điền khoá OpenAI API
cp .env.example .env
# Nội dung .env: OPENAI_API_KEY=sk-...
```

## 4. Hướng dẫn chạy nhanh

### 4.1. Dùng trong Python cho một caption

```python
from attr_noise import AttributeNoise

# Tiếng Việt
noiser_vi = AttributeNoise.for_language("vi")
noisy, edits = noiser_vi.inject(
    "Người phụ nữ mặc áo phông cộc tay màu trắng, quần bò xanh nước biển, đeo ba lô đen.",
    families=("color", "type"),  # ("color",), ("type",), hoặc cả hai
    mode="all",                  # "all" | "prob" | "k"
    seed=0,
)
print(noisy)
print([(e.old, e.new) for e in edits])

# Tiếng Anh
noiser_en = AttributeNoise.for_language("en")
noisy_en, edits_en = noiser_en.inject(
    "A woman wearing a white short-sleeved t-shirt, dark blue jeans, and black sneakers.",
    mode="k",
    k=2,
    seed=0,
)

# Nạp từ điển tuỳ chỉnh (ví dụ do lexicon_llm vừa sinh ra)
custom = AttributeNoise.from_dir("../lexicon_llm/output/vi")
```

### 4.2. Chạy dòng lệnh (CLI) cho cả tập dữ liệu

Hỗ trợ trực tiếp 3 định dạng phổ biến:
- **`.json`**: danh sách object dạng person-search (`[{"id": ..., "file_path": ..., "split": "train", "captions": [...]}, ...]`, khớp với VN3K, CUHK-PEDES, ICFG-PEDES, RSTPReid) hoặc có trường `"caption"`.
- **`.jsonl`**: mỗi dòng một JSON có `"caption"` hoặc `"captions"`.
- **`.txt`**: mỗi dòng một caption.

```bash
cd attr_noise

# Chạy cho tập dữ liệu tiếng Việt (ví dụ VN3K)
python -m attr_noise.scripts.inject_noise \
    --input path/to/vn3k.json \
    --output output_vi_r0.2 \
    --lang vi --ratio 0.2 --families color type --mode all --seed 0 --split train

# Chạy cho tập dữ liệu tiếng Anh (ví dụ CUHK-PEDES)
python -m attr_noise.scripts.inject_noise \
    --input path/to/reid_raw.json \
    --output output_cuhk_r0.2 \
    --lang en --ratio 0.2 --families color type --mode all --seed 0 --split train

# Hoặc chạy qua file cấu hình YAML
python -m attr_noise.scripts.inject_noise --config configs/example_vi.yaml
```

**Bảng tham số CLI (`attr_noise.scripts.inject_noise`):**

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--input` | *(bắt buộc)* | Đường dẫn file dữ liệu vào (`.json`, `.jsonl`, `.txt`) |
| `--output` | *(bắt buộc)* | Thư mục ghi kết quả |
| `--lang` | `vi` | Ngôn ngữ từ điển tích hợp (`vi` hoặc `en`) |
| `--lexicon-dir` | `None` | Thư mục từ điển ngoài (chứa `lexicon.tsv` + `rules.yaml`), ưu tiên hơn `--lang` |
| `--ratio` | `0.2` | Tỷ lệ caption bị thêm nhiễu trong `[0, 1]` |
| `--families` | `color type` | Họ thuộc tính được phép sửa (`color`, `type`, hoặc cả hai) |
| `--mode` | `all` | `all`: sửa hết; `prob`: sửa từng thuộc tính với xác suất `--noise-prob`; `k`: sửa đúng `--k` thuộc tính |
| `--noise-prob` | `1.0` | Xác suất sửa từng thuộc tính (chỉ dùng khi `--mode prob`) |
| `--k` | `None` | Số thuộc tính cần sửa mỗi caption (chỉ dùng khi `--mode k`) |
| `--seed` | `0` | Hạt giống ngẫu nhiên (tái lập 100%) |
| `--split` | `train` | Chỉ áp lên các entry có `split == giá trị này` (bỏ trống = áp tất cả) |
| `--config` | `None` | File YAML cấu hình (tham số CLI nếu truyền thêm sẽ ghi đè YAML) |

**4 file đầu ra trong thư mục `--output`:**
- `noisy.{json|jsonl|txt}`: dữ liệu sau khi thêm nhiễu (giữ nguyên định dạng gốc; với JSON/JSONL tự thêm `captions_clean` và `is_clean`).
- `flags.npy`: mảng `uint8` (`1` = sạch, `0` = nhiễu), đúng thứ tự các caption mục tiêu.
- `edits.jsonl`: mỗi caption nhiễu 1 dòng ghi `uid`, `caption_clean`, `caption_noisy` và danh sách `edits` (`family`, `attr_type`, `old`, `new`, `old_group`, `new_group`, `span_old`, `span_new`).
- `summary.json`: thống kê tổng số caption, số caption sửa được, số chỗ sửa trung bình và toàn bộ tham số chạy.

### 4.3. (Tùy chọn) Sinh từ điển ngôn ngữ bằng `lexicon_llm`

```bash
cd lexicon_llm

# Ước tính số lần gọi & chi phí (không gọi API)
python -m lexicon_llm.run estimate --lang all

# Sinh từ điển cho tiếng Việt, tiếng Anh, hoặc cả hai vào output/{lang}/
python -m lexicon_llm.run generate --lang vi
python -m lexicon_llm.run generate --lang en
python -m lexicon_llm.run generate --lang all

# Hoặc xuất thẳng vào thư mục từ điển tích hợp của attr_noise
python -m lexicon_llm.run generate --lang vi --out ../attr_noise/attr_noise/lexicons/vi
```

## 5. Kiểm thử tự động

```bash
cd attr_noise && pytest -v tests
cd lexicon_llm && pytest -v tests
```

---

# Phần II — Chi tiết cơ chế hoạt động

## 1. Tổng quan kiến trúc 2 giai đoạn

Cơ chế được thiết kế theo hướng **Hybrid Neuro-Symbolic**: để LLM làm việc nó giỏi nhất (liệt kê từ đồng nghĩa đa ngôn ngữ ở mức từ vựng), còn mã nguồn giữ quyền kiểm soát tuyệt đối phần bóc tách vị trí ký tự, luật ngữ pháp và chọn giá trị thay thế tất định.

```text
                       GIAI ĐOẠN 1: lexicon_llm (chạy 1 lần / ngôn ngữ, không đọc dataset)
┌──────────────────────┐    3 lời gọi LLM (strict JSON)    ┌──────────────────────────────────────┐
│ lexicon_llm/         │ ────────────────────────────────► │ Bộ từ điển ngôn ngữ (2 file chuẩn):  │
│   schema.yaml        │    items / colors / sleeves_parts │  • lexicon.tsv  (từ vựng + nhãn)     │
│ (nhóm + confusable   │ ◄── cache SHA-256 (0 USD chạy lại)│  • rules.yaml   (luật ngôn ngữ +     │
│  + luật vi/en)       │    + hậu kiểm Norm & can_replace  │                  cặp confusable)     │
└──────────────────────┘                                   └──────────────────┬───────────────────┘
                                                                              │ nạp vào Lexicon
                                                                              ▼
                       GIAI ĐOẠN 2: attr_noise (chạy miễn phí, hàng nghìn câu/giây, mọi dataset)
┌──────────────────────┐   1. text_norm.py   ┌───────────────────┐   2. lexicon.py    ┌─────────────────────┐
│ Caption gốc bất kỳ   │ ──────────────────► │ Token + char_span │ ─────────────────► │ Thuộc tính hợp lệ   │
│ (VN3K, CUHK-PEDES,   │   chuẩn hoá chữ,    │ + số mệnh đề      │  khớp dài nhất,    │ (loại ambiguous,    │
│  ICFG-PEDES, ...)    │   tách câu giữ biên │                   │  gắn món & lọc lỗi │  part, negated...)  │
└──────────────────────┘                     └───────────────────┘                    └──────────┬──────────┘
                                                                                                 │
                                             ┌───────────────────┐   3. noise.py                 │
                                             │ Caption nhiễu     │ ◄─────────────────────────────┘
                                             │ + danh sách Edit  │  loại old_group & confusable,
                                             │ (span_old/new)    │  chỉ thay cụm can_replace=1,
                                             └───────────────────┘  áp đúng char_span & match_case
```

**Vì sao tách 2 giai đoạn thay vì gọi LLM trực tiếp trên từng caption hoặc dùng POS tagger?**
- **Chi phí hằng số $O(1)$ thay vì $O(N_{\text{caption}})$:** chỉ tốn 3 lời gọi API (~0.006 USD cho cả `vi` và `en`), thay vì gọi trên 7.700 câu VN3K (~5 USD) hay 68.000 câu CUHK-PEDES (~50 USD).
- **Kiểm soát chặt và tái lập 100%:** thay thế đúng `char_span`, biết chính xác từng cặp `old → new` và đảm bảo không tự ý viết lại phần còn lại của câu.
- **Không lệ thuộc POS tagger:** tránh lỗi tách từ/nhận diện sai substring của `underthesea` (như bắt `"than"` trong `"thanh niên"`, `"đồng"` trong `"đồng hồ"`) và không làm hỏng dấu câu khi ghép chuỗi.

---

## 2. Cơ sở khung thuộc tính (`schema.yaml`) & Định dạng từ điển 2 file

### 2.1. Cơ sở khoa học của khung phân loại trong `lexicon_llm/schema.yaml`

Khung thuộc tính được xây dựng theo **2 nguyên tắc cốt lõi**:
- **Cùng nhóm = đồng nghĩa thị giác** (thay cho nhau câu vẫn đúng với ảnh, ví dụ `áo phông` ↔ `áo thun`, `t-shirt` ↔ `tee`).
- **Khác nhóm = loại trừ thị giác** (thay sang nhóm khác chắc chắn tạo mâu thuẫn với ảnh).

Nguồn gốc các nhóm:
- **`item_slots` & `sleeves`:** kế thừa từ chuẩn bài toán *Pedestrian Attribute Recognition (PAR)* của **PA-100K, PETA, RAP, Market-1501 Attribute** (thân trên `top`, thân dưới `bottom`, túi `bag`, tay áo `sleeve`, phụ kiện `accessory`), **UT-Zappos50K** (giày dép `footwear`), và **LVIS** (mũ `hat`):
  - `top` (6 nhóm): `tshirt`, `shirt`, `jacket`, `hoodie`, `sweater`, `sleeveless`.
  - `bottom` (3 nhóm): `long_pants`, `shorts`, `skirt_dress`.
  - `footwear` (5 nhóm): `sneakers`, `dress_shoes`, `boots`, `sandals`, `slippers`.
  - `bag` (3 nhóm): `backpack`, `handbag`, `crossbody_bag`.
  - `hat` (4 nhóm): `cap`, `helmet`, `beanie`, `sun_hat`.
  - `accessory`: nhóm rỗng (`kính`, `khẩu trang`, `khăn`, `glasses`, `watch`...) — không đổi loại món nhưng **vẫn sở hữu và đổi được màu**.
  - `sleeve` (2 nhóm): `short_sleeve`, `long_sleeve`.
- **`colors` (11 nhóm màu cơ bản):** dựa theo **11 Basic Color Terms (Berlin & Kay, 1969)**, trùng với bảng màu chuẩn của **PETA** và **MuCo-TBPS**: `black`, `white`, `gray`, `blue`, `green`, `red`, `yellow`, `orange`, `purple`, `pink`, `brown_beige`.

### 2.2. Cấu trúc file `lexicon.tsv` (6 cột)

Mỗi dòng khai báo một cụm từ đã chuẩn hoá (cách nhau bằng ký tự Tab `\t`):

| Cột | Giá trị | Ý nghĩa |
|---|---|---|
| `phrase` | chuỗi thường | Cụm từ thuộc tính (ví dụ `áo phông`, `dark blue`, `tóc`, `hair`) |
| `attr_type` | `top \| bottom \| footwear \| bag \| hat \| accessory \| sleeve \| color \| part` | Loại thuộc tính (`part` là bộ phận/chi tiết không phải trang phục như tóc, chữ, sọc, đế giày, điện thoại...) |
| `group` | mã nhóm hoặc rỗng | Nhóm đồng nghĩa dùng chung cho mọi ngôn ngữ (`tshirt`, `blue`, `short_sleeve`...); để trống với cụm mơ hồ, `accessory` và `part` |
| `is_ambiguous` | `0` hoặc `1` | `0`: rõ nhóm, sửa được; `1`: chỉ nhận diện để gắn màu/chặn khớp nhầm, **không sửa** (ví dụ `áo`, `quần`, `xanh`, `shirt`, `pants`) |
| `can_replace` | `0` hoặc `1` | `1`: cụm phổ thông nằm trong tập thay thế (**Tối ưu 1**); `0`: chỉ dùng để nhận diện, không bao giờ được chọn làm giá trị thay vào |
| `requires_color_word` | `0` hoặc `1` | Chỉ dùng cho `color`: `1` nghĩa là chỉ tính là màu khi đứng ngay sau từ dẫn màu trong `color_markers` (ví dụ `"da"`, `"kem"` trong tiếng Việt) |

### 2.3. Cấu trúc file `rules.yaml` (luật ngôn ngữ + `confusable`)

`rules.yaml` tách toàn bộ khác biệt ngữ pháp giữa các ngôn ngữ ra khỏi mã Python:

| Trường | Tiếng Việt (`vi`) | Tiếng Anh (`en`) | Vai trò trong `attr_noise` |
|---|---|---|---|
| `color_position` | `after` | `before_or_after` | Vị trí màu so với món đồ (`áo trắng` vs `white shirt` / `shirt is white`) |
| `sleeve_position` | `after` | `before` | Vị trí tay áo so với áo (`áo cộc tay` vs `short-sleeved t-shirt`) |
| `color_modifier_position` | `after` | `before` | Vị trí từ sắc độ so với màu (`xanh nhạt` vs `dark blue`) |
| `clause_separators` | `",;.:!?"` | `",;.:!?"` | Dấu ngắt mệnh đề — không bao giờ gắn thuộc tính vượt qua dấu câu |
| `max_gap_words` | `4` | `2` | Số từ "lạ" tối đa được phép nằm giữa món đồ và màu |
| `color_markers` | `[màu, mầu]` | `[]` | Từ dẫn màu dùng để xác nhận cụm có `requires_color_word = 1` |
| `color_bridges` | `[màu, mầu, có, với, là, mang, sắc]` | `[colored, color, in, is, are, of]` | Từ nối đứng giữa món và màu không tính vào `max_gap_words` |
| `color_modifiers` | `[đậm, nhạt, sáng, tối, tươi, sẫm...]` | `[dark, light, bright, pale, deep...]` | Từ sắc độ được gộp chung vào span màu khi thay thế |
| `color_stop_words` | `[]` | `[and, or, but, with, wearing, carrying, holding]` | Từ chặn không cho màu gắn tràn sang món kế tiếp |
| `negation_words` & `max_negation_gap` | `[không, chẳng, chả, chưa]`, `3` | `["not", "no", "without", "never"]`, `3` | Từ phủ định trong phạm vi 3 từ trước món → bỏ qua món đó |
| `spelling_variants` | `balo→[ba, lô]`, `giầy→[giày]`, `mầu→[màu]`... | `tshirt→[t, shirt]`, `grey→[gray]`, `sneaker→[sneakers]`... | Quy biến thể chính tả/số ít–số nhiều về 1 dạng chuẩn |
| `confusable` | Dùng chung theo mã nhóm | Dùng chung theo mã nhóm | Cấm đổi qua lại giữa các cặp dễ nhìn nhầm (**Tối ưu 2**) |

---

## 3. Giai đoạn 1 — Sinh từ điển ngôn ngữ zero-shot (`lexicon_llm/`)

Khi chạy `python -m lexicon_llm.run generate --lang <lang>`, hệ thống thực hiện 4 bước:

1. **Phân rã thành 3 tác vụ độc lập ([`lexicon_llm/schema.py`](lexicon_llm/lexicon_llm/schema.py)):**
   - `items_task(lang)`: sinh `canonical` (1–3 cụm phổ thông nhất, `can_replace=1`), `synonyms` (`can_replace=0`), danh từ chung `ambiguous`, và `accessories`.
   - `colors_task(lang)`: sinh 11 nhóm màu (`canonical`, `synonyms`, `requires_color_word`) và màu mơ hồ `ambiguous`.
   - `sleeves_and_parts_task(lang)`: sinh cụm tay áo (`short_sleeve`, `long_sleeve`) và danh sách `parts` (bộ phận cơ thể, chi tiết hoạ tiết, vật nền hay mang màu như tóc, chữ, sọc, logo, điện thoại, tường...).
2. **Gọi OpenAI API với `Structured Outputs` & Cache SHA-256 ([`lexicon_llm/llm.py`](lexicon_llm/lexicon_llm/llm.py)):**
   - Gửi `strict: true` JSON Schema kèm danh sách `enum` mã nhóm cố định → LLM không thể trả sai cấu trúc hoặc bịa tên nhóm ngoài `schema.yaml`.
   - Khóa cache là `SHA-256([model, temperature, name, system, user, schema])` lưu trong `runs/zero_shot/llm_cache.jsonl`. Chạy lại sẽ đọc thẳng từ cache với 0 USD chi phí; file cache chịu được lỗi ngắt giữa chừng (tự bỏ qua dòng cuối bị cắt dở).
3. **Chuẩn hoá, khử trùng lặp & hậu kiểm ([`lexicon_llm/build.py`](lexicon_llm/lexicon_llm/build.py)):**
   - Chuẩn hoá từng cụm bằng `Norm` (cùng thuật toán với `attr_noise/text_norm.py`) để hai biến thể như `"balo"` và `"ba lô"` chỉ tạo **1 dòng duy nhất**.
   - Nạp dữ liệu theo **thứ tự ưu tiên giảm dần**: `món rõ nhóm → màu rõ nhóm → tay áo rõ nhóm → accessory → ambiguous → part`, đảm bảo cụm mơ hồ không bao giờ ghi đè cụm rõ nghĩa.
   - Kiểm tra bất biến: mọi nhóm rõ có dữ liệu đều phải có ít nhất 1 dòng `can_replace = 1`.
4. **Đóng gói đầu ra ([`lexicon_llm/run.py`](lexicon_llm/lexicon_llm/run.py)):**
   - Ghi `lexicon.tsv` (từ vựng do LLM sinh + mã lọc).
   - Ghi `rules.yaml` bằng cách **trích trực tiếp** phần luật ngôn ngữ và `confusable` từ `schema.yaml` (không để LLM tự sinh luật).
   - Ghi `manifest.json` chứa phiên bản, model, thống kê số dòng và mã băm SHA-256 toàn bộ file.

---

## 4. Giai đoạn 2 — Bóc tách & Tiêm nhiễu trên caption (`attr_noise/`)

Mỗi caption được xử lý hoàn toàn độc lập qua **6 bước**:

### Bước 2.1 — Chuẩn hoá & tách token giữ `char_span` ([`attr_noise/text_norm.py`](attr_noise/attr_noise/text_norm.py))

- Quét **trực tiếp trên caption gốc** bằng regex `WORD = re.compile(r"\w+")` (`WORD.finditer(text)`) để lấy chính xác vị trí ký tự `(m.start(), m.end())`.
- **Vì sao không chạy NFC lên cả câu rồi `re.split()`?**
  1. Ký tự tiếng Việt ở dạng NFD (chữ + dấu tách rời = 2 ký tự) khi chuyển NFC sẽ rút còn 1 ký tự → làm lệch chỉ số ký tự so với caption gốc.
  2. `re.split()` làm mất hoàn toàn `(start, end)` và phá dấu câu/dấu gạch nối (`t-shirt`, dấu phẩy, khoảng trắng kép) khi ghép lại.
  3. `re.split()` không thể tách các từ viết dính như `"balo"` thành `"ba"` và `"lô"`.
- Với mỗi từ khớp được:
  1. Đếm số ký tự thuộc `clause_separators` trong đoạn `text[prev_end:m.start()]` để tăng chỉ số mệnh đề `clause`.
  2. Chuẩn hoá riêng từ đó qua `normalize_word`: hạ chữ thường → NFD → quy dấu thanh tiếng Việt kiểu cũ sang kiểu mới (`hòa → hoà`, `thủy → thuỷ`) → NFC.
  3. Tra `spelling_variants`: nếu có biến thể 1 → nhiều từ (như `balo → ["ba", "lô"]` hoặc `tshirt → ["t", "shirt"]`), sinh nhiều `Token` **dùng chung đúng biên ký tự `(m.start(), m.end())` của từ gốc**.

Ví dụ trên `"đeo balo đen"`:
```text
tokens[0] = Token(norm="đeo", start=0, end=3, clause=0)
tokens[1] = Token(norm="ba",  start=4, end=8, clause=0)   # dùng chung span (4, 8)
tokens[2] = Token(norm="lô",  start=4, end=8, clause=0)   # dùng chung span (4, 8)
tokens[3] = Token(norm="đen", start=9, end=12, clause=0)
```
Khi `("ba", "lô")` khớp với mục `ba lô` trong từ điển, `span = (tokens[1].start, tokens[2].end) = (4, 8)` trả về chính xác chữ `"balo"` trên câu gốc.

### Bước 2.2 — Khớp cụm dài nhất & gộp sắc độ ([`Lexicon.match`](attr_noise/attr_noise/lexicon.py))

- Quét từ trái sang phải; tại mỗi vị trí `i`, thử độ dài từ `max_n` giảm dần về `1` (**greedy longest-match**), chỉ khớp các token nằm **cùng mệnh đề** (`clause`).
  - Nhờ đó `"áo khoác gió"` khớp nguyên cụm thay vì tách thành `"áo"` + `"khoác"`, `"xanh nước biển"` khớp nguyên cụm thay vì dừng ở `"xanh"`.
- Khi khớp trúng cụm `color`:
  - **Gộp từ sắc độ (`color_modifiers`):** nếu `color_modifier_position == "after"` (`vi`), mở rộng sang phải để nuốt các từ sắc độ liền kề (`"xanh dương"` + `"nhạt"` → `"xanh dương nhạt"`). Nếu `"before"` (`en`), mở rộng sang trái không đè lên match trước đó (`"dark"` + `"blue"` → `"dark blue"`).
  - **Đánh dấu `anchored`:** `True` nếu token đứng ngay trước (cùng mệnh đề) nằm trong `color_markers` (`màu`, `mầu`).

### Bước 2.3 — Gắn kết thuộc tính & Lọc 6 trường hợp không chắc chắn ([`Lexicon.recognize`](attr_noise/attr_noise/lexicon.py))

1. **Gom danh sách món đồ (`Item`):** mọi match có `attr_type` thuộc `top, bottom, footwear, bag, hat, accessory`.
2. **Gắn tay áo (`sleeve`) vào áo (`top`) gần nhất cùng mệnh đề:**
   - `sleeve_position == "after"` (`vi`): tìm món `top` gần nhất đứng **trước** (`áo phông cộc tay`).
   - `sleeve_position == "before"` (`en`): tìm món `top` gần nhất đứng **sau** (`short-sleeved t-shirt`).
3. **Gắn màu (`color`) vào món đồ hoặc bộ phận (`part`) gần nhất cùng mệnh đề (`_color_owner`, `_scan_owner`):**
   - `color_position == "after"` (`vi`): duyệt **lùi** về bên trái.
   - `color_position == "before_or_after"` (`en`): duyệt **tiến** về bên phải trước (`white shirt`); nếu không gặp chủ sở hữu hợp lệ mới duyệt **lùi** (`jacket is red`).
   - Trong lúc duyệt: nhảy qua cụm `color` khác; không tính các từ trong `color_bridges`, `color_modifiers` và cụm `sleeve` vào khoảng cách `n_other`; dừng ngay khi gặp từ trong `color_stop_words` (`and`, `with`, `wearing`...) **trừ trường hợp** token kế tiếp lại là một `color` (để xử lý đúng cụm hai màu như `"red and white shoes"`).
4. **Lọc các thuộc tính không đủ tin cậy (gán `valid = False` kèm lý do):**

| Lý do lọc (`reason`) | Khi nào kích hoạt | Ví dụ minh hoạ |
|---|---|---|
| `ambiguous` | Cụm có `is_ambiguous = 1` (danh từ chung hoặc màu mơ hồ) | `"áo"`, `"quần"`, `"xanh"`, `"shirt"`, `"colorful"` |
| `unattached` | Không tìm thấy món sở hữu cùng mệnh đề, hoặc vượt quá `max_gap_words` | Màu/tay áo đứng tách biệt ở mệnh đề khác |
| `color_of_part` | Chủ sở hữu gần nhất là một `part` (không phải trang phục) | `"tóc đen"`, `"chữ đỏ"`, `"đế trắng"`, `"black hair"`, `"white stripes"` |
| `needs_color_word` | Cụm màu có `requires_color_word = 1` nhưng `anchored = False` | `"da"` trong `"da trắng"` bị bỏ; `"màu da"` / `"mầu da"` được giữ |
| `multi_color` | Một món đồ có từ 2 màu trở lên gắn vào nó | `"áo phông trắng đen"`, `"red and white shoes"` |
| `negated` | Có từ trong `negation_words` xuất hiện trong `max_negation_gap` (3) từ trước món đồ | `"không đeo kính màu đen"`, `"not wearing a cap"` |

### Bước 2.4 — Chọn giá trị thay thế & 2 điểm tối ưu ([`attr_noise/noise.py`](attr_noise/attr_noise/noise.py))

Với mỗi thuộc tính hợp lệ thuộc `families` (`"color"` và/hoặc `"type"`):

1. **Lọc nhóm cấm (`_banned_groups`) — Tối ưu 2 (`confusable`):**
   - Loại bỏ `old_group` (đảm bảo đổi sang nhóm khác).
   - Loại bỏ mọi nhóm nằm chung cặp trong bảng `confusable[attr_type]` của `rules.yaml`:
     - `top`: `jacket ↔ hoodie`
     - `footwear`: `slippers ↔ sandals`, `sneakers ↔ dress_shoes`
     - `color`: `black ↔ gray`, `red ↔ pink`, `brown_beige ↔ yellow`
   - Giúp câu nhiễu mâu thuẫn rõ rệt với ảnh gốc mà **không cần 2 caption/ảnh**.
2. **Chọn cụm thay từ pool phổ thông (`replace_pools`) — Tối ưu 1 (`can_replace`):**
   - Pool thay thế **chỉ chứa** các dòng rõ nhóm có `can_replace = 1` (1–3 cụm đời thường nhất mỗi nhóm, ví dụ nhóm `jacket` chỉ thay bằng `"áo khoác"`/`"áo gió"`, không bao giờ thay bằng `"áo măng tô"` hay `"áo comple"`).
   - Nếu vị trí gốc không có từ dẫn màu (`anchored = False`), lọc bỏ các cụm thay có `requires_color_word = 1` (ví dụ không thay `"đen"` thành `"be"` nếu không có chữ `"màu"` đứng trước).
   - Ngăn mô hình học đường tắt (*text-only shortcut*) mà **không cần đếm tần suất trên từng dataset**.
3. **Tính tất định (`caption_rng`) & 3 chế độ chọn chỗ sửa (`inject`):**
   - Khởi tạo `np.random.default_rng([seed, sha256(uid or caption)[:8]])` nên kết quả của một caption **không phụ thuộc thứ tự duyệt**.
   - `mode="all"`: sửa toàn bộ thuộc tính thay được.
   - `mode="prob"`: giữ độc lập từng chỗ sửa với xác suất `noise_prob`.
   - `mode="k"`: xáo ngẫu nhiên nhưng **ưu tiên chọn mỗi món đồ một thuộc tính trước** (nếu câu có đủ món thì `k=2` sẽ sửa trên 2 món khác nhau); nếu câu không đủ `k` thuộc tính hợp lệ thì giữ nguyên câu gốc.

### Bước 2.5 — Viết lại câu trên `char_span` gốc (`apply_edits`, `match_case`)

- `match_case(old, new)`: nếu cụm gốc viết IN HOA toàn bộ (`SHOPPING BAG`) → cụm mới IN HOA (`CROSSBODY BAG`); nếu viết hoa chữ đầu (`Áo phông`) → viết hoa chữ đầu (`Áo khoác`).
- `apply_edits(caption, edits)`: sắp xếp các `Edit` theo `span_old`, kiểm tra không chồng lấn, ghép xen kẽ các đoạn không sửa với cụm mới bằng bộ đếm độ dài cộng dồn `cur_len` để ghi chính xác `span_new`. **Mọi dấu câu, khoảng trắng và chữ ngoài các span sửa được giữ nguyên từng ký tự.**

### Bước 2.6 — Áp lên tập dữ liệu ([`attr_noise/dataset.py`](attr_noise/attr_noise/dataset.py))

- Duyệt phẳng mọi caption mục tiêu (lọc `split` nếu có), chạy thử `noiser.inject()` độc lập cho từng caption để thu danh sách các caption sửa được (`editable_indices`).
- Rút ngẫu nhiên đồng đều đúng `int(ratio * total)` caption (không ép `max_per_image = 1`, không yêu cầu `min_slots >= 2`), thay vào bản sao dữ liệu và xuất đồng bộ `noisy.*`, `flags.npy`, `edits.jsonl`, `summary.json`.

---

## 5. Truy vết từng bước trên caption thật (Tiếng Việt & Tiếng Anh)

### Ví dụ 1 — Tiếng Việt (từ VN3K)

**Câu gốc:**
> `Một phụ nữ tóc màu đen được cắt ngắn ngang cổ, mặc áo phông ngắn tay màu xanh dương, quần màu đen và đi giày thể thao màu đen.`

1. **Tách token & mệnh đề:** dấu phẩy chia câu thành 3 mệnh đề (`clause 0`: `...ngang cổ`, `clause 1`: `mặc áo phông...xanh dương`, `clause 2`: `quần màu đen...màu đen`).
2. **Khớp từ điển (`match`):**
   - `clause 0`: `tóc` (`part`), `đen` (`color/black`, `anchored=True`), `cổ` (`part`).
   - `clause 1`: `áo phông` (`top/tshirt`), `ngắn tay` (`sleeve/short_sleeve`), `xanh dương` (`color/blue`, `anchored=True`).
   - `clause 2`: `quần` (`bottom`, `ambiguous`), `đen` (`color/black`, `anchored=True`), `giày thể thao` (`footwear/sneakers`), `đen` (`color/black`, `anchored=True`).
3. **Gắn kết & lọc (`recognize`, hướng `after` — duyệt lùi):**
   - `đen` ở `clause 0` gặp `tóc` (`part`) → **loại (`color_of_part`)**, giữ nguyên `"tóc màu đen"`.
   - `quần` là `ambiguous` → **không đổi loại**, nhưng vẫn sở hữu màu `đen` phía sau nên màu `đen` của quần vẫn sửa được.
   - 6 thuộc tính hợp lệ: `áo phông`, `ngắn tay`, `xanh dương`, `đen` (quần), `giày thể thao`, `đen` (giày).
4. **Rút giá trị thay (`can_replace=1`, loại `confusable`) & viết lại (`seed=0`):**
   - `áo phông → áo khoác`, `ngắn tay → dài tay`, `xanh dương → đen`, `đen → trắng`, `giày thể thao → xăng đan`, `đen → đỏ đô`.
5. **Câu nhiễu đầu ra:**
   > `Một phụ nữ tóc màu đen được cắt ngắn ngang cổ, mặc áo khoác dài tay màu đen, quần màu trắng và đi xăng đan màu đỏ đô.`

### Ví dụ 2 — Tiếng Anh (từ CUHK-PEDES)

**Câu gốc:**
> `A pedestrian with dark hair is wearing red and white shoes, a black hooded sweatshirt, and black pants.`

1. **Khớp từ điển (`match`):** `hair` (`part`), `red` (`color/red`), `white` (`color/white`), `shoes` (`footwear`, `ambiguous`), `black` (`color/black`), `hooded sweatshirt` (`top/hoodie`), `black` (`color/black`), `pants` (`bottom`, `ambiguous`).
2. **Gắn kết & lọc (`recognize`, hướng `before_or_after` — duyệt tiến trước):**
   - `dark` là `color_modifier`, không đứng cạnh màu nên không tạo match; `hair` giữ nguyên.
   - `red` duyệt tiến qua `and` (được phép vì kế tiếp là `white` cũng là `color`) → cả `red` và `white` cùng gắn vào `shoes` → **loại cả hai (`multi_color`)**, giữ nguyên `"red and white shoes"`.
   - `shoes` và `pants` là `ambiguous` → giữ nguyên danh từ, chỉ sửa màu của `pants`.
   - `hooded sweatshirt` (`can_replace=0`, nhóm `hoodie`) được nhận diện đúng và thay bằng cụm phổ thông khác nhóm (loại trừ `jacket` do cặp `confusable: [jacket, hoodie]`).
3. **Rút giá trị thay & viết lại (`seed=0`):**
   - `black → white`, `hooded sweatshirt → tank top`, `black → purple`.
4. **Câu nhiễu đầu ra:**
   > `A pedestrian with dark hair is wearing red and white shoes, a white tank top, and purple pants.`

---

## 6. Kết quả thực nghiệm kiểm chứng & Mở rộng

### Kết quả chạy thực tế trên 2 bộ dữ liệu khác ngôn ngữ (cùng 1 bộ code, không chỉnh sửa)

| Bộ dữ liệu | Ngôn ngữ | Tổng caption train | Sửa được | Tỷ lệ nhiễu (`ratio=0.2`) | Trung bình chỗ sửa / câu | Chi phí API |
|---|---|---:|---:|---:|---:|---:|
| **VN3K** | Tiếng Việt (`vi`) | 7.734 | **7.708 (99.7%)** | 1.546 | 5.21 | 0 USD |
| **CUHK-PEDES** | Tiếng Anh (`en`) | 68.126 | **66.106 (97.0%)** | 13.625 | 3.85 | 0 USD |

### Hạn chế đã biết & Hướng mở rộng

- **Đánh đổi thiết kế:** Vì ưu tiên sự gọn nhẹ và độc lập dataset, cơ chế không áp các luật ngữ nghĩa chuyên biệt như đổi động từ theo món (`đeo` → `xách`), lọc giới tính (`nam` ↔ `váy`) hay đối chiếu caption thứ 2 cùng ảnh (`sibling`), nên một tỷ lệ nhỏ câu nhiễu có thể hơi sượng về mặt ngữ cảnh.
- **Mở rộng sang ngôn ngữ mới (ví dụ tiếng Trung `zh`, tiếng Nhật `ja`):** Không cần sửa mã Python — chỉ thêm 1 khối ngôn ngữ trong [`lexicon_llm/schema.yaml`](lexicon_llm/schema.yaml) rồi chạy `python -m lexicon_llm.run generate --lang <lang>` là dùng trực tiếp được với `attr_noise`.
- **Tài nguyên kiến trúc cũ:** Toàn bộ mã baseline (`underthesea`), dữ liệu nhiễu cũ và tài liệu phân tích chi tiết của phiên bản chuyên biệt VN3K được lưu trữ nguyên vẹn trong [`legacy/`](legacy/README.md).
