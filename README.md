# 🧸 Toy Box Searcher - Nhận diện hộp đồ chơi & Tra cứu thông tin
👉 **[Truy cập ứng dụng trực tuyến tại đây](https://toy-box-searcher.streamlit.app/)**

Hệ thống thị giác máy tính kết hợp AI đa phương thức thông minh (**Hybrid Architecture: PaddleOCR 3.x + Google Gemini Flash qua `google-genai`**) giúp nhận diện chữ trên bao bì đồ chơi, trích xuất thương hiệu, dòng sản phẩm & mã định danh (SKU), và tra cứu sản phẩm theo khu vực địa lý — tối ưu hóa tốc độ cực nhanh trên CPU và tự động kích hoạt thị giác AI khi gặp ảnh khó.

---

## 📋 Yêu cầu hệ thống

| Thành phần | Yêu cầu tối thiểu |
|---|---|
| Hệ điều hành | Windows 10/11 (64-bit), Linux, macOS |
| Python | 3.11.9 (khuyên dùng, **không dùng 3.12+**) |
| RAM | 4 GB trở lên (8 GB khuyên dùng) |
| CPU | Bất kỳ (Intel/AMD x86-64) |
| GPU | **Không cần** (CPU-only) |
| Kết nối mạng | Cần để tìm kiếm sản phẩm & gọi AI bổ trợ (Serper.dev / DuckDuckGo, Gemini API) |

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

### Bước 3 — Cấu hình API Key (Khuyên dùng)

Tạo tệp `.streamlit/secrets.toml` trong thư mục dự án (hoặc cấu hình trong **Settings → Secrets** trên Streamlit Cloud):

```toml
GOOGLE_API_KEY = "AIzaSy..."
SERPER_API_KEY = "your_serper_api_key"
```

- `GOOGLE_API_KEY`: Kích hoạt **Hybrid AI Fallback** (Gemini Flash) khi gặp ảnh khó/mờ/lóa sáng (lấy miễn phí tại [Google AI Studio](https://aistudio.google.com/)).
- `SERPER_API_KEY`: Kích hoạt tìm kiếm **Google Search API chính thức qua Serper.dev** (tặng 2.500 lượt miễn phí tại [serper.dev](https://serper.dev/), trả kết quả chuẩn xác theo khu vực Việt Nam / Toàn cầu). Nếu chưa cấu hình, hệ thống tự động dự phòng sang Google Search Grounding và `ddgs`.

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
├── ocr_extractor.py     # Nhận diện chữ PaddleOCR + pipeline trích xuất từ khóa nâng cao
├── gemini_fallback.py   # Hybrid AI fallback dùng Google GenAI SDK (google.genai Client)
├── preprocessing.py     # Tiền xử lý ảnh (CLAHE, Bilateral Filter, Unsharp Masking)
├── search_engine.py     # Tìm kiếm đa tầng (Serper.dev + Grounding + ddgs), xếp hạng & kiểm tra link 404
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
   ├── _group_horizontal_boxes()  → Gộp các hộp chữ cùng hàng ngang gần nhau
   ├── Geometry Boost             → Tọa độ Y & chiều cao bbox: tăng điểm chữ to ở nửa trên hộp
   ├── normalize_ocr_confusions() → Chuẩn hóa lỗi OCR số/chữ: 0↔O, 1↔I/l, 5↔S, 8↔B
   ├── correct_ocr_spelling()     → Hiệu chỉnh lỗi chính tả OCR 1 ký tự theo từ điển tiêu đề
   ├── N-gram Token Merging       → Ghép cặp từ/box liền kề bị detector tách rời
   ├── split_glued_words()        → Tách từ dính liền (tiền tố, CamelCase) do font cách điệu
   ├── is_noise_text()            → Lọc rác bao bì, số lô đầu 0, mảnh cắt xén & cảnh báo đa ngữ
   ├── match_brand()              → Exact match → Spaceless → Levenshtein/Ratio (chặn len < 4)
   ├── match_product_line()       → So khớp dòng sản phẩm theo cấu trúc phân cấp thương hiệu
   ├── extract_sku_or_model()     → Regex trích xuất mã SKU/Model + lọc loại trừ thông số kỹ thuật
   ├── Fuzzy Deduplication        → Khử trùng lặp các biến thể lỗi chính tả OCR của cùng 1 từ
   ├── Hybrid Fallback            → Kích hoạt Gemini Flash nếu thiếu thương hiệu / từ khóa / tin cậy thấp
   └── extract_text_and_keywords()→ Sắp xếp tiêu đề theo thứ tự đọc tự nhiên (trên→dưới, trái→phải)
        │
        ▼
🌐  search_engine.py
   ├── extract_smart_query()      → Chấm điểm lượng thông tin + gắn hậu tố "đồ chơi" (VN) / "toys" (Global)
   ├── _search_with_serper()      → Tầng 0A: Google Search API (Serper.dev) phân tách khu vực VN / Toàn cầu
   ├── _search_with_gemini_grounding() → Tầng 0B: Google Search Grounding (nếu có quota)
   ├── _execute_ddgs_query()      → Tầng 1–3: Dự phòng ddgs (us-en cho toàn cầu, gộp khu vực)
   ├── _score_search_result()     → Ưu tiên trang chi tiết sản phẩm/SKU, đẩy trang chủ gốc xuống cuối
   ├── is_irrelevant_entry()      → Chặn Wikipedia, Fandom, từ điển, trang hướng dẫn & link quảng cáo
   └── _is_url_alive()            → Kiểm tra song song HTTP loại bỏ link 404/410/hết hạn
        │
        ▼
🖥️  app.py (Streamlit UI)
   ├── Hiển thị danh sách từng bước xử lý theo thời gian thực (render_execution_steps)
   ├── 3 tab ảnh: Ảnh gốc chuẩn hóa / Ảnh tăng cường / Khoanh vùng chữ OCR (chống đè chữ)
   ├── Bảng OCR kèm màu trạng thái & độ tin cậy
   ├── Ô tìm kiếm thông minh tự động duy trì hậu tố "toys"
   └── Thẻ kết quả tìm kiếm chi tiết, trực quan
```

---

## 🧠 Các Kỹ thuật Tối ưu hóa OCR & Xử lý Ngôn ngữ Chuyên sâu

Nhằm giải quyết triệt để các hạn chế cố hữu của OCR trên bao bì sản phẩm (font chữ cách điệu, lóa bóng bao bì, bố cục đồ họa phức tạp và chữ rác thông tin pháp lý), hệ thống tích hợp các cơ chế xử lý nâng cao:

### 1. Chuẩn hóa nhầm lẫn ký tự OCR (Character Confusion Normalization)
- **Vấn đề:** OCR thường nhầm lẫn giữa chữ cái và chữ số tương đồng về hình học (`0 ↔ O`, `1 ↔ I / l / |`, `5 ↔ S`, `8 ↔ B`). Nếu hạ ngưỡng so khớp mờ (fuzzy threshold) để bù đắp sẽ gây ra hiện tượng khớp sai diện rộng.
- **Giải pháp:** Hệ thống áp dụng quy trình chuẩn hóa hai chiều chuyên biệt trước khi đưa vào bộ so khớp: chuyển đổi số thành chữ cái khi tìm kiếm thương hiệu/dòng sản phẩm, và chuyển đổi chữ cái tương đồng thành số khi bóc tách mã sản phẩm (SKU).

### 2. Ghép cặp token liền kề (Adjacent Token / N-gram Merging)
- **Vấn đề:** Nhiều tên thương hiệu hoặc dòng sản phẩm gồm nhiều từ thường bị text detector tách thành các bounding box rời rạc nằm cạnh nhau.
- **Giải pháp:** Tự động sinh các ứng viên ghép nối token liền kề ở cả cấp độ hộp chữ (box-level) và cấp độ từ đơn lẻ (word-level) dưới dạng có khoảng trắng và không khoảng trắng trước khi đưa vào bộ nhận diện.

### 3. Tách từ dính liền do font nghệ thuật (De-concatenation / Word Splitting)
- **Vấn đề:** Trên bao bì đồ chơi, nhiều font chữ tiêu đề được thiết kế cách điệu dính liền nhau (không có dấu cách) hoặc dạng CamelCase, khiến công cụ tìm kiếm không nhận diện được các từ khóa riêng biệt.
- **Giải pháp:** Áp dụng bộ tách từ thông minh: tách các tiền tố thông dụng đứng trước danh từ in hoa và bóc tách cấu trúc CamelCase thành các từ độc lập có dấu cách.

### 4. Chặn `partial_ratio` với chuỗi quá ngắn (Short String Guard)
- **Vấn đề:** Khi so sánh chuỗi ngắn (2–3 ký tự), thuật toán `partial_ratio` rất dễ sinh ra kết quả dương tính giả nghiêm trọng (chuỗi con ngẫu nhiên bị khớp vào một từ khóa có nghĩa).
- **Giải pháp:** Thiết lập rào chắn: chỉ cho phép áp dụng `partial_ratio` khi độ dài cả hai chuỗi so sánh **≥ 4 ký tự**. Các chuỗi ngắn hơn bắt buộc phải vượt qua so khớp chính xác (exact match) hoặc khoảng cách Levenshtein rất chặt chẽ.

### 5. Cấu trúc phân cấp dòng sản phẩm theo thương hiệu (Brand-Scoped Hierarchy)
- **Vấn đề:** Danh mục dòng sản phẩm rất đa dạng và có thể trùng lặp với các danh từ thông dụng trong ngôn ngữ tự nhiên.
- **Giải pháp:** Sử dụng cấu trúc từ điển phân cấp theo nhóm thương hiệu. Khi đã xác định được thương hiệu chính, bộ quét ưu tiên so khớp trong không gian dòng sản phẩm thuộc nhóm thương hiệu đó, vừa tăng tốc độ xử lý vừa triệt tiêu khả năng nhầm lẫn chéo.

### 6. Trích xuất mã sản phẩm & Lọc ngữ cảnh thông minh (Context-Aware Filtering)
- **Vấn đề:** Trên bao bì xuất hiện rất nhiều cụm số dễ bị nhầm lẫn giữa mã sản phẩm (SKU) với thông số kỹ thuật (số lượng mảnh ghép, số chi tiết, độ tuổi khuyến nghị, năm sản xuất).
- **Giải pháp:** 
  - Áp dụng các mẫu biểu thức chính quy (Regex) đặc trưng cho định dạng mã sản phẩm công nghiệp đồ chơi.
  - **Lọc ngữ cảnh (Context Filtering):** Tự động phát hiện và loại bỏ các con số đứng liền kề với các từ chỉ định quy cách (`pcs`, `pieces`, `ages`, `age`, `tuổi`, `tháng`, `mảnh`, `chi tiết`...) và lọc bỏ các con số trong khoảng năm sản xuất thông dụng.

### 7. Khử trùng lặp lỗi chính tả OCR (Fuzzy Deduplication)
- **Vấn đề:** Do quét trên nhiều bản ảnh (ảnh gốc và ảnh tăng cường độ tương phản) hoặc chữ xuất hiện ở nhiều mặt của bao bì, OCR có thể đọc cùng một từ nhiều lần nhưng với các sai số chính tả nhỏ khác nhau (ví dụ một từ bị đọc thành 2 biến thể lệch 1–2 ký tự). Việc nhồi nhét cả 2 biến thể vào câu truy vấn sẽ làm hỏng kết quả tìm kiếm.
- **Giải pháp:** Cơ chế `add_token` tích hợp bộ lọc mờ: nếu một từ mới chuẩn bị thêm vào có độ tương đồng xấp xỉ cao (`fuzz.ratio ≥ 75%` hoặc khoảng cách Levenshtein $\le 2$ đối với các từ có độ dài từ 5 ký tự trở lên) so với một từ đã tồn tại, từ mới sẽ tự động bị loại bỏ, bảo đảm câu truy vấn luôn cô đọng và sạch sẽ.

### 8. Bộ lọc thông tin pháp lý, quy chuẩn đóng gói & nhãn phụ đa ngữ
- **Vấn đề:** Các vỏ hộp phân phối chính hãng luôn in dày đặc thông tin pháp lý, cảnh báo an toàn, mã lô sản xuất, chứng nhận tiêu chuẩn và nhãn phụ nhiều thứ tiếng (Anh, Pháp, Tây Ban Nha, Việt...), dễ lọt vào từ khóa tìm kiếm.
- **Giải pháp:** 
  - Tích hợp bộ từ điển dừng (Stopwords) chuyên sâu lọc bỏ các thuật ngữ đóng gói, mã lô (`lote`, `batch`), cảnh báo nghẹt thở, quy chuẩn an toàn.
  - Tự động nhận diện và loại bỏ các mảnh chữ có cấu trúc in hoa/thường bất thường sinh ra do lỗi nhận diện mã vạch hoặc thông tin ký hiệu nhỏ.
  - Chuẩn hóa tiếng Việt có dấu về dạng ASCII không dấu (`NFKD`) khi kiểm tra từ dừng để bắt trọn các cảnh báo an toàn tiếng Việt.

### 9. Khai thác hình học Bounding Box & Geometry Boost Scoring
- **Vấn đề:** Chữ nhỏ về cảnh báo pháp lý ở đáy hộp thường làm loãng từ khóa chính, trong khi tên thương hiệu và tên sản phẩm thường có cỡ chữ lớn và nằm ở vị trí trung tâm hoặc nửa trên bao bì.
- **Giải pháp:** Sử dụng trực tiếp tọa độ hộp bao `rec_boxes` [x1, y1, x2, y2] từ PaddleOCR 3.x để tính toán trọng số hình học:
  - **Chữ kích thước lớn:** Thưởng điểm mạnh cho các dòng chữ có chiều cao nổi bật.
  - **Vị trí nửa trên bao bì:** Ưu tiên vị trí hiển thị của tiêu đề và thương hiệu.
  - **Chữ nhỏ sát đáy bao bì:** Trừ điểm mạnh các dòng chữ nhỏ ở góc đáy (vùng thông tin pháp lý).

### 10. Chấm điểm theo lượng thông tin (Information Entropy) trong Tra cứu
- **Vấn đề:** Khi rút gọn câu truy vấn, các mạo từ hoặc giới từ ngắn thường vô tình chiếm chỗ của các danh từ riêng định danh sản phẩm.
- **Giải pháp:** Trong `search_engine.py`, các từ khóa được tính điểm theo giá trị phân biệt: thương hiệu và mã sản phẩm nhận điểm cao nhất, tiếp theo là dòng sản phẩm và các danh từ có độ dài lớn (nhiều ký tự, mang lượng thông tin entropy cao); các mạo từ/giới từ thông dụng (`the`, `a`, `of`...) được hạ điểm để không bao giờ chiếm chỗ của từ khóa cốt lõi.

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
│  - Pipeline lọc nhiễu & tối ưu hóa ngôn ngữ            │
└────────────────────────────────────────────────────────┘
           │
           ├─► [ĐỦ TỪ KHÓA & TIN CẬY CAO?] ──(CÓ)────────┐
           │   (≥ 2 từ khóa & max confidence ≥ 75%)      │
           ▼ (KHÔNG: Ảnh mờ, lóa sáng, thiếu từ khóa)    │
┌────────────────────────────────────────────────────────┐│
│  TẦNG 2: Google Gemini Flash Vision Fallback           ││
│  - Sử dụng Google GenAI SDK mới (google-genai Client)  ││
│  - Tự động gọi: gemini-flash-latest / gemini-3.5-flash-lite ││
│  - Đọc nhãn bao bì phức tạp, nhận diện ngữ cảnh đồ chơi││
│  - Trích xuất: Brand, Product Line, SKU / Set Number   ││
└────────────────────────────────────────────────────────┘│
           │                                             │
           ▼                                             │
┌────────────────────────────────────────────────────────┐│
│  HỢP NHẤT TỪ KHÓA BẢO TOÀN THỨ TỰ (Merge Engine)       │◄┘
│  - Giữ nguyên trật tự từ tự nhiên (Natural Token Order)│
│  - Khử trùng lặp mờ & ưu tiên từ vựng cốt lõi          │
└────────────────────────────────────────────────────────┘
           │
           ▼
┌────────────────────────────────────────────────────────┐
│  TÌM KIẾM SẢN PHẨM ĐA TẦNG (Serper.dev + ddgs)         │
│  - Tách biệt "đồ chơi" (VN) và "toys" (Toàn cầu)       │
│  - Chấm điểm trang sản phẩm/SKU, đẩy trang chủ xuống   │
│  - Lọc 100% Wikipedia/quảng cáo & kiểm tra link 404    │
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

### 4. 🔍 Serper.dev Google Search API & `ddgs` — Tìm kiếm thông tin sản phẩm
- **Ưu tiên Serper.dev (`SERPER_API_KEY`):** Truy vấn trực tiếp Google Search theo khu vực (`gl="vn", hl="vi"` với hậu tố `"đồ chơi"` cho Việt Nam; `gl="us", hl="en"` với hậu tố `"toys"` cho Toàn cầu).
- **Dự phòng đa tầng:** Tự động chuyển sang Google Search Grounding hoặc `ddgs >= 9.0.0` khi không có key hoặc hết quota.
- **Xếp hạng & Kiểm tra link sống (`requests`):** Ưu tiên các trang chi tiết sản phẩm khớp mã SKU/từ khóa, đẩy trang chủ gốc xuống cuối, loại bỏ Wikipedia/Fandom/quảng cáo và kiểm tra song song HTTP để lọc bỏ link `404`/`410`/hết hạn.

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
