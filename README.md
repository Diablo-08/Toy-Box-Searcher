# 🧸 Toy Box Searcher - Nhận diện hộp đồ chơi & Tra cứu thông tin
👉 **[Truy cập ứng dụng trực tuyến tại đây](https://toy-box-searcher.streamlit.app/)**

Hệ thống thị giác máy tính kết hợp AI đa phương thức thông minh (**Hybrid Architecture: PaddleOCR 3.x + Google Gemini Flash qua `google-genai`**) giúp nhận diện chữ trên bao bì đồ chơi, trích xuất thương hiệu, dòng sản phẩm & mã SKU, và tra cứu sản phẩm theo khu vực địa lý — tối ưu hóa tốc độ cực nhanh trên CPU và tự động kích hoạt thị giác AI khi gặp ảnh khó.

---

## 📋 Yêu cầu hệ thống

| Thành phần | Yêu cầu tối thiểu |
|---|---|
| Hệ điều hành | Windows 10/11 (64-bit), Linux, macOS |
| Python | 3.11.9 (khuyên dùng, **không dùng 3.12+**) |
| RAM | 4 GB trở lên (8 GB khuyên dùng) |
| CPU | Bất kỳ (Intel/AMD x86-64) |
| GPU | **Không cần** (CPU-only) |
| Kết nối mạng | Cần để tìm kiếm sản phẩm & gọi AI bổ trợ (DuckDuckGo, Gemini API) |

---

## 🚀 Cài đặt & Chạy ứng dụng (Windows)

### Bước 1 — Tạo môi trường ảo Python

```bash
python -m venv venv
venv\Scripts\activate
```

### Bước 2 — Cài đặt toàn bộ thư viện

```bash
pip install -r requirements.txt
```

> ⚠️ **Lưu ý:** `paddlepaddle` và `paddleocr` có kích thước lớn (~1.5 GB). Lần đầu tải về mô hình có thể mất 5–15 phút tùy tốc độ mạng. Các lần chạy sau sẽ dùng bộ nhớ cache cục bộ.

### Bước 3 — Cấu hình API Key Gemini Flash (Khuyên dùng cho tính năng Hybrid)

Để kích hoạt tính năng **Hybrid AI Fallback** khi gặp ảnh khó/mờ/lóa sáng, tạo tệp `.streamlit/secrets.toml` trong thư mục dự án:

```toml
GOOGLE_API_KEY = "AIzaSy..."
```

*(Lấy API key miễn phí tại [Google AI Studio](https://aistudio.google.com/). Nếu không cấu hình key, hệ thống vẫn hoạt động bình thường bằng PaddleOCR cục bộ).*

### Bước 4 — Chạy ứng dụng

```bash
streamlit run app.py
```

Mở trình duyệt tại địa chỉ: **http://localhost:8501**

---

## 📁 Cấu trúc thư mục

```
toy_box_searcher/
│
├── app.py               # Giao diện web Streamlit (UI chính)
├── ocr_extractor.py     # Nhận diện chữ PaddleOCR + 7 kỹ thuật trích xuất từ khóa nâng cao
├── gemini_fallback.py   # Hybrid AI fallback dùng Google GenAI SDK (google.genai Client)
├── preprocessing.py     # Tiền xử lý ảnh (CLAHE, Bilateral Filter, Unsharp Masking)
├── search_engine.py     # Tìm kiếm DuckDuckGo + hậu tố "toys" + lọc Wikipedia/Fandom
├── requirements.txt     # Danh sách thư viện phụ thuộc
└── README.md            # Tài liệu hướng dẫn (file này)
```

---

## 🔄 Luồng xử lý (Pipeline)

```
📷 Upload ảnh (JPG/PNG)
        │
        ▼
🖼️  preprocessing.py
   ├── normalize_image()          → Sửa EXIF, chuyển RGB→BGR, resize về 960px
   └── preprocess_image()         → Bilateral Filter + CLAHE + Unsharp Masking
        │
        ▼
🔍  ocr_extractor.py
   ├── run_ocr()                  → PaddleOCR 3.x predict() trích xuất text + rec_boxes
   ├── Geometry Boost             → Tọa độ Y & chiều cao bbox: tăng điểm chữ to ở nửa trên hộp
   ├── normalize_ocr_confusions() → Chuẩn hóa lỗi OCR số/chữ: 0↔O, 1↔I/l, 5↔S, 8↔B
   ├── N-gram Token Merging       → Ghép cặp từ/box liền kề: "HOT" + "WHEELS" → "HOTWHEELS"
   ├── is_noise_text()            → Lọc cảnh báo an toàn (chuẩn hóa tiếng Việt NFKD)
   ├── match_brand()              → Exact match → Spaceless → Levenshtein/Ratio (chặn len < 4)
   ├── match_product_line()       → So khớp dòng sản phẩm trong phạm vi Brand đã nhận diện
   ├── extract_sku_or_model()     → Regex SKU theo hãng (LEGO 5 số, Nerf F+4, Mattel H+...)
   │                                + Lọc ngữ cảnh thông minh (loại trừ pcs/pieces/ages/tuổi)
   ├── Hybrid Fallback            → Kích hoạt Gemini Flash nếu từ khóa < 2 hoặc tin cậy < 0.75
   └── extract_text_and_keywords()→ Tổng hợp & giữ nguyên thứ tự tự nhiên (natural order)
        │
        ▼
🌐  search_engine.py
   ├── extract_smart_query()      → Ghép query tự nhiên + LUÔN thêm hậu tố "toys" ở cuối
   ├── is_irrelevant_entry()      → Chặn triệt để Wikipedia, Fandom, Wikia, từ điển
   ├── ThreadPoolExecutor         → Truy vấn song song vn-vi + wt-wt
   └── search_toy_info()          → 3 tầng fallback, cache kết quả 1 giờ
        │
        ▼
🖥️  app.py (Streamlit UI)
   ├── Bảng OCR kèm màu trạng thái & độ tin cậy
   ├── Huy hiệu nhận diện Hybrid (⚡ Flash OCR / 🤖 Gemini Flash)
   ├── Ô tìm kiếm thông minh tự động duy trì hậu tố "toys"
   └── Thẻ kết quả tìm kiếm chi tiết, trực quan
```

---

## 🧠 7 Kỹ thuật Tối ưu hóa OCR Chuyên sâu

Nhằm giải quyết triệt để các hạn chế cố hữu của OCR trên bao bì đồ chơi (font chữ cách điệu, lóa bóng, bố cục phức tạp), hệ thống tích hợp 7 kỹ thuật tối ưu hóa trong `ocr_extractor.py`:

### 1. Chuẩn hóa nhầm lẫn ký tự OCR (Character Confusion Normalization)
- **Vấn đề:** OCR thường nhầm giữa chữ cái và số tương đồng hình học (`0 ↔ O`, `1 ↔ I / l / |`, `5 ↔ S`, `8 ↔ B`). Nếu hạ ngưỡng fuzzy matching để nhận diện sẽ gây ra hiện tượng khớp sai diện rộng.
- **Giải pháp:** Áp dụng hàm `normalize_ocr_confusions_for_brand` và `normalize_ocr_confusions_for_digits` hoán đổi ký tự trước khi so khớp:
  - `LEG0` → `LEGO`
  - `HOTWHEEL5` → `Hot Wheels`
  - `8ANDAI` → `Bandai`
  - `HA5BR0` → `Hasbro`

### 2. Ghép cặp token liền kề (Adjacent Token / N-gram Merging)
- **Vấn đề:** Các thương hiệu hoặc dòng sản phẩm gồm nhiều từ thường bị detector tách thành các bounding box rời rạc (ví dụ: Box 1: `"HOT"`, Box 2: `"WHEELS"`).
- **Giải pháp:** Tự động ghép nối các token và box liền kề thành dạng có dấu cách và dạng liền ký tự (`"HOT WHEELS"` và `"HOTWHEELS"`) trước khi đưa vào bộ so khớp thương hiệu và dòng sản phẩm.

### 3. Chặn `partial_ratio` với chuỗi quá ngắn
- **Vấn đề:** Khi so khớp chuỗi ngắn (2–3 ký tự), thuật toán `partial_ratio` dễ gây ra kết quả dương tính giả nghiêm trọng (ví dụ: từ `"NE"` trong `"ONE"` bị nhận diện nhầm thành `"NERF"`, `"BA"` bị khớp thành `"BANDAI"`).
- **Giải pháp:** Thiết lập rào chắn nghiêm ngặt: chỉ cho phép `partial_ratio` khi độ dài cả hai chuỗi so sánh **≥ 4 ký tự**. Chuỗi ngắn hơn chỉ được chấp nhận nếu vượt qua so khớp chính xác hoặc khoảng cách Levenshtein rất nhỏ.

### 4. Dòng sản phẩm theo thương hiệu (Brand-Scoped Product Lines)
- **Vấn đề:** Danh mục dòng sản phẩm đồ chơi rất đa dạng và có thể trùng từ khóa thông dụng.
- **Giải pháp:** Cấu trúc từ điển phân cấp `BRAND_PRODUCT_LINES`:
  - **LEGO:** `Technic`, `City`, `Ninjago`, `Star Wars`, `Creator`, `Speed Champions`, `Duplo`, `Icons`...
  - **Hot Wheels:** `Monster Trucks`, `Car Culture`, `Team Transport`, `Track Stars`, `Mario Kart`...
  - **Bandai:** `Gunpla`, `High Grade (HG)`, `Master Grade (MG)`, `Real Grade (RG)`...
  - **Transformers:** `Studio Series`, `Legacy`, `Masterpiece`, `Generations`...
  - **Nerf:** `Elite 2.0`, `Ultra`, `Rival`, `Mega`, `Hyper`...
  - Khi đã phát hiện được Brand, bộ nhận diện chỉ ưu tiên quét trong nhánh dòng sản phẩm của thương hiệu đó, giúp tăng độ chính xác và giảm thời gian xử lý.

### 5. Regex SKU theo từng hãng & Lọc ngữ cảnh thông minh
- **Vấn đề:** Số trên hộp đồ chơi thường bị nhầm giữa mã SKU sản phẩm và số lượng mảnh ghép hoặc độ tuổi khuyến nghị (ví dụ: `"42143 500 PCS AGES 8+"` → `500` bị nhận nhầm thành SKU).
- **Giải pháp:** 
  - Regex thiết kế riêng theo định dạng đặc trưng của từng hãng:
    - **LEGO:** 5 chữ số tiêu chuẩn (`42143`, `10300`...)
    - **Nerf:** 1 chữ cái + 4 chữ số (`F0931`...)
    - **Mattel / Hot Wheels:** 1–2 chữ cái + 3–4 ký tự (`HNJ81`...)
  - **Context-aware filtering:** Tự động loại bỏ bất kỳ con số nào đứng ngay trước hoặc sau các từ chỉ định thông số như `pcs`, `pieces`, `pièces`, `ages`, `age`, `tuổi`, `tháng`, `mảnh`. Đồng thời loại bỏ các năm (1980–2030).

### 6. Chuẩn hóa tiếng Việt có dấu về ASCII (NFKD) khi lọc rác
- **Vấn đề:** Bao bì đồ chơi phân phối tại Việt Nam có nhiều thông tin cảnh báo an toàn và pháp lý bằng tiếng Việt có dấu hoặc bị gõ sai dấu.
- **Giải pháp:** Hàm `strip_vietnamese_accents()` dùng `unicodedata.normalize('NFKD')` đưa văn bản về dạng ASCII không dấu để so khớp với tập `VIETNAMESE_STOPWORDS` (ví dụ: *"Cảnh báo: không thích hợp cho trẻ dưới 3 tuổi"*). Văn bản gốc vẫn được lưu giữ trọn vẹn cho việc hiển thị và truy vấn.

### 7. Khai thác tọa độ Bounding Box & Geometry Boost Scoring
- **Vấn đề:** Các chữ nhỏ về pháp lý/cảnh báo ở góc dưới thường làm loãng từ khóa chính. Tên thương hiệu và tên sản phẩm thường có cỡ chữ to nhất và nằm ở nửa trên của hộp.
- **Giải pháp:** Sử dụng tọa độ `rec_boxes` [x1, y1, x2, y2] từ PaddleOCR 3.x để tính toán trọng số:
  - **Text to (chiều cao box ≥ 6% chiều cao ảnh):** `+25 điểm`
  - **Nằm ở nửa trên bao bì (rel_y ≤ 0.5):** `+20 điểm`
  - **Chữ nhỏ ở đáy bao bì (chiều cao box < 2.5% & rel_y > 0.8):** `-30 điểm`

---

## 🤖 Kiến trúc Mô hình Hybrid (PaddleOCR 3.x + Google GenAI SDK)

Hệ thống kết hợp mô hình OCR sâu truyền thống chạy trên CPU và mô hình thị giác AI đa phương thức đám mây (Multimodal Vision) theo kiến trúc phân tầng:

```
[Ảnh Hộp Đồ Chơi Đầu Vào]
           │
           ▼
┌────────────────────────────────────────────────────────┐
│  TẦNG 1: PaddleOCR 3.x (Offline trên CPU ~0.6s)        │
│  - Tiền xử lý: Bilateral Filter + CLAHE + Unsharp      │
│  - Trích xuất rec_texts + rec_boxes                    │
│  - 7 kỹ thuật lọc nhiễu & so khớp thương hiệu/SKU      │
└────────────────────────────────────────────────────────┘
           │
           ├─► [ĐỦ TỪ KHÓA & TIN CẬY CAO?] ──(CÓ)────────┐
           │   (≥ 2 từ khóa & max confidence ≥ 75%)      │
           ▼ (KHÔNG: Ảnh mờ, lóa sáng, thiếu từ khóa)    │
┌────────────────────────────────────────────────────────┐│
│  TẦNG 2: Google Gemini Flash Vision Fallback           ││
│  - Sử dụng Google GenAI SDK mới (google-genai Client)  ││
│  - Tự động gọi: gemini-2.5-flash / gemini-1.5-flash    ││
│  - Đọc nhãn bao bì phức tạp, nhận diện ngữ cảnh đồ chơi││
│  - Trích xuất: Brand, Product Line, SKU / Set Number   ││
└────────────────────────────────────────────────────────┘│
           │                                             │
           ▼                                             │
┌────────────────────────────────────────────────────────┐│
│  HỢP NHẤT TỪ KHÓA BẢO TOÀN THỨ TỰ (Merge Engine)       │◄┘
│  - Giữ nguyên trật tự từ tự nhiên (Natural Token Order)│
│  - Ưu tiên: Thương hiệu → Dòng sản phẩm → SKU → Tên    │
└────────────────────────────────────────────────────────┘
           │
           ▼
┌────────────────────────────────────────────────────────┐
│  TÌM KIẾM SẢN PHẨM (DuckDuckGo Search)                 │
│  - Luôn gắn hậu tố "toys" ở cuối câu truy vấn          │
│  - Lọc bỏ 100% Wikipedia, Fandom, Wikia, từ điển       │
│  - Song song khu vực vn-vi & toàn cầu wt-wt            │
└────────────────────────────────────────────────────────┘
```

### So sánh & Lợi ích của kiến trúc Hybrid

| Tiêu chí | Chỉ dùng OCR cục bộ | Chỉ dùng AI Cloud | **Kiến trúc Hybrid (Hệ thống hiện tại)** |
|---|---|---|---|
| **Tốc độ xử lý** | Siêu nhanh (~0.6s - 1.2s) | Chậm (~2.5s - 5.0s) | **Siêu nhanh ~0.6s** cho 85% ảnh; ~1.5s cho ảnh khó |
| **Chi phí / Quota API** | Hoàn toàn miễn phí | Tốn phí & quota mỗi lần quét | **Tiết kiệm 85-90% quota**, chỉ gọi khi cần thiết |
| **Xử lý ảnh mờ / lóa đèn** | Dễ sót chữ hoặc sai nét | Rất tốt | **Rất tốt** nhờ Gemini Flash bọc lót phía sau |
| **Nhận diện Logo cách điệu** | Dễ nhầm nếu font phức tạp | Nhận diện xuất sắc | **Nhận diện xuất sắc** kết hợp RapidFuzz + Gemini |
| **Độ ổn định hệ thống** | Chạy tốt offline | Sập nếu mất mạng hoặc hết quota | **Vẫn hoạt động bình thường** kể cả khi không có mạng/key |

### Khi nào Gemini Flash được tự động kích hoạt?
1. Số lượng từ khóa tin cậy tìm được `< 2` (`MIN_KEYWORDS = 2`).
2. **HOẶC** Độ tin cậy tối đa của các dòng chữ OCR `< 75%` (`MIN_CONFIDENCE = 0.75`).
3. **HOẶC** PaddleOCR không phát hiện được chữ (do ảnh quá tối, góc chụp khuất hoặc lóa bề mặt bao bì).

---

## 🛠️ Công cụ & Thư viện sử dụng

### 1. 🖥️ Streamlit — Giao diện Web App
- **Phiên bản:** `>= 1.30.0`
- Cung cấp giao diện tương tác người dùng: tải ảnh lên, hiển thị bảng chữ nhận diện với màu sắc chỉ báo tin cậy, ô tìm kiếm từ khóa thông minh có thể tinh chỉnh lại.
- Tự động duy trì hậu tố `toys` khi người dùng nhập lại từ khóa để tìm kiếm.

### 2. 🧠 PaddleOCR 3.x + PaddlePaddle — Nhận diện chữ (OCR)
- **Phiên bản:** `paddleocr >= 3.0.0`, `paddlepaddle >= 3.0.0`
- Sử dụng API `ocr.predict()` trả về đồng thời `rec_texts`, `rec_scores` và `rec_boxes` (tọa độ pixel `[x1, y1, x2, y2]`).
- Đã được vá tương thích Windows CPU (vô hiệu hóa xung đột oneDNN MKLDNN & New IR).
- Khởi tạo warmup JIT giúp triệt tiêu độ trễ lần chạy đầu tiên.

### 3. 🤖 Google GenAI SDK (`google-genai`) — Hybrid Fallback AI
- **Phiên bản:** `google-genai >= 0.1.0` (hỗ trợ kép `google.generativeai` cũ nếu môi trường yêu cầu).
- Sử dụng chuẩn `genai.Client(api_key=...)` mới nhất của Google, thay thế cho thư viện cũ đã deprecated.
- Tự động chuyển đổi ảnh OpenCV/PIL thành buffer ảnh chuẩn và gửi kèm prompt tối ưu nhận diện đồ chơi.

### 4. 🔍 DuckDuckGo Search (`ddgs`) — Tìm kiếm thông tin sản phẩm
- **Phiên bản:** `>= 9.0.0`
- **Tự động gắn hậu tố `"toys"`:** Giúp công cụ tìm kiếm hiểu rõ ngữ cảnh đồ chơi, tránh nhầm lẫn sang các đối tượng cùng tên (ví dụ: phim ảnh, bài hát, địa danh).
- **Lọc trang thông tin không mong muốn:** Bộ lọc `is_irrelevant_entry()` loại bỏ triệt để Wikipedia, Wikimedia, Fandom, Wikia và các trang từ điển, ưu tiên các trang thương mại, video trên tay và trang sản phẩm chính hãng.
- **Bảo toàn thứ tự từ:** Không xáo trộn thứ tự từ khóa theo điểm số, giữ nguyên cấu trúc tên sản phẩm gốc.

### 5. 🔤 RapidFuzz — So khớp chuỗi xấp xỉ
- **Phiên bản:** `>= 3.0.0`
- Sử dụng kết hợp Exact match, Levenshtein distance và Fuzz ratio.
- Tích hợp lớp phòng thủ chặn chuỗi ngắn dưới 4 ký tự để ngăn chặn false positives.

### 6. 🖼️ OpenCV & Pillow — Tiền xử lý hình ảnh
- `Pillow` xử lý xoay ảnh theo EXIF điện thoại và chuyển đổi chuẩn màu RGB.
- `OpenCV` thực hiện Bilateral Filter khử bóng nhựa bao bì, CLAHE nâng tương phản và Unsharp Masking viền chữ.

---

## ⚠️ Các vấn đề đã biết & Giải pháp

### 1. PaddlePaddle 3.x Windows — Lỗi oneDNN / PIR
**Giải pháp đã tích hợp:** Vá trực tiếp trong `ocr_extractor.py`:
```python
import paddle.inference as paddle_inf
_original = paddle_inf.create_predictor
def _safe_create_predictor(config):
    config.disable_mkldnn()
    config.enable_new_ir(False)
    return _original(config)
paddle_inf.create_predictor = _safe_create_predictor
```

### 2. Thư viện `google-generativeai` deprecated
**Giải pháp đã tích hợp:** Nâng cấp sang `google-genai` với cơ chế tương thích kép trong `gemini_fallback.py`:
```python
try:
    from google import genai
    _NEW_GENAI_SDK = True
except ImportError:
    try:
        import google.genai as genai
        _NEW_GENAI_SDK = True
    except ImportError:
        import google.generativeai as genai
        _NEW_GENAI_SDK = False
```

### 3. ddgs DNS Timeout trên Windows
**Giải pháp đã tích hợp:** Ép `primp.Client` sử dụng `dns_resolver="system"` (Win32 OS resolver) thay vì Rust Hickory UDP 53 trong `search_engine.py`.

---

## 🔭 Hướng phát triển

| Tính năng | Mức độ ưu tiên | Ghi chú |
|---|---|---|
| Hỗ trợ GPU (CUDA) | Cao | Thêm `paddlepaddle-gpu` cho máy có NVIDIA GPU |
| Cache kết quả tìm kiếm xuống DB | Trung bình | Dùng SQLite lưu từ khóa → kết quả |
| Hỗ trợ ảnh chụp trực tiếp từ webcam | Thấp | Tích hợp `st.camera_input()` |
| Docker container hóa | Thấp | Đóng gói môi trường đồng nhất cho deployment |
