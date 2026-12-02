"""
Module: app.py
Mục đích: Ứng dụng web giao diện người dùng (Streamlit) nhận diện chữ trên ảnh hộp đồ chơi,
          trích xuất từ khóa thương hiệu/SKU và tra cứu thông tin sản phẩm trên Internet theo khu vực.
          Đảm bảo: Xóa sạch dữ liệu cũ khi tải ảnh mới, cập nhật ô tìm kiếm tự động,
          và lọc từ khóa độ tin cậy trên 95% (100% không lấy Wikipedia).
Tác giả: Senior Computer Vision Engineer & Python Developer
Môi trường: Python 3.11.9, Streamlit 1.x
"""

import time
import urllib.parse
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Import các module chức năng tự xây dựng
from preprocessing import normalize_image, preprocess_image
from ocr_extractor import extract_text_and_keywords, get_last_ocr_boxes
from search_engine import search_toy_info, extract_domain, get_last_search_error

# ==============================================================================
# CẤU HÌNH TRANG STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Toy Box Searcher - Nhận diện hộp đồ chơi",
    page_icon="🧸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
        /* Giữ nút mở Sidebar bên trái hoạt động, chỉ ẩn các nút Fork, GitHub, Deploy và menu 3 chấm */
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        header[data-testid="stHeader"] div[data-testid="stToolbarActions"],
        header[data-testid="stHeader"] div[data-testid="stAppDeployButton"],
        header[data-testid="stHeader"] span[data-testid="stMainMenu"],
        header[data-testid="stHeader"] div[data-testid="stMainMenu"] {
            display: none !important;
            visibility: hidden !important;
        }
        header[data-testid="stHeader"] button[data-testid="stExpandSidebarButton"] {
            visibility: visible !important;
            pointer-events: auto !important;
        }
        header[data-testid="stHeader"] div[data-testid="stDecoration"] {
            display: none !important;
            visibility: hidden !important;
        }
        
        /* Ẩn triệt để cụm nút badge / avatar / vương miện ở góc dưới bên phải */
        div[class*="viewerBadge"], 
        div[data-testid="stStatusWidget"],
        footer {
            display: none !important;
            visibility: hidden !important;
        }
        
        /* Cân đối lại khoảng trắng phía trên cho giao diện khít đẹp */
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 0rem !important;
        }
    </style>
""", unsafe_allow_html=True)

# Custom CSS để giao diện trực quan, hiện đại và chuẩn công nghiệp
st.markdown(
    """
    <style>
    /* Căn lề đều (Justify) cho nội dung văn bản trong thanh bên trái (Sidebar) */
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {
        text-align: justify !important;
        text-justify: inter-word;
        line-height: 1.55;
    }

    /* Tiêu đề chính nổi bật (Hero Header) */
    .hero-header {
        background: linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 60%, #ECFEFF 100%);
        border: 1px solid #DBEAFE;
        border-left: 6px solid #2563EB;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.08);
    }
    .main-title {
        font-size: 2.65rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.15;
        margin-bottom: 0.35rem;
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .main-title-text {
        background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 55%, #0284C7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .sub-title {
        font-size: 1.02rem;
        color: #475569;
        line-height: 1.5;
        margin-bottom: 0;
    }
    /* Bo góc nhẹ cho hình ảnh & tab gọn đẹp */
    div[data-testid="stImage"] img {
        border-radius: 10px;
        border: 1px solid #E2E8F0;
    }
    .speed-badge {
        display: inline-block;
        background-color: #ECFDF5;
        color: #059669;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 6px;
        border: 1px solid #A7F3D0;
        margin-bottom: 10px;
    }
    .region-badge {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 4px;
        border: 1px solid #FCD34D;
        margin-bottom: 8px;
    }
    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: transform 0.15s ease-in-out, box-shadow 0.15s ease-in-out;
    }
    .result-card:hover {
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
        transform: translateY(-2px);
    }
    .domain-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        margin-bottom: 6px;
    }
    .result-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #1D4ED8;
        text-decoration: none;
    }
    .result-title:hover {
        text-decoration: underline;
    }
    .result-body {
        font-size: 0.95rem;
        color: #374151;
        margin-top: 6px;
        line-height: 1.45;
    }
    .direct-links-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 10px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def reset_app_data() -> None:
    """Xóa sạch toàn bộ dữ liệu, hình ảnh, từ khóa và kết quả của ảnh cũ."""
    st.session_state.current_file_id = None
    st.session_state.image_original_bgr = None
    st.session_state.image_enhanced_bgr = None
    st.session_state.raw_texts = []
    st.session_state.ocr_boxes = []
    st.session_state.final_keyword = ""
    st.session_state.search_results = []
    st.session_state.search_error = None
    st.session_state.keyword_box = ""
    st.session_state.ocr_time_seconds = 0.0
    st.session_state.ocr_success = False


def init_session_state() -> None:
    """Khởi tạo các biến trong st.session_state để quản lý trạng thái ứng dụng."""
    if "current_file_id" not in st.session_state:
        st.session_state.current_file_id = None
    if "image_original_bgr" not in st.session_state:
        st.session_state.image_original_bgr = None
    if "image_enhanced_bgr" not in st.session_state:
        st.session_state.image_enhanced_bgr = None
    if "raw_texts" not in st.session_state:
        st.session_state.raw_texts = []
    st.session_state.ocr_boxes = []
    if "ocr_boxes" not in st.session_state:
        st.session_state.ocr_boxes = []
    if "final_keyword" not in st.session_state:
        st.session_state.final_keyword = ""
    if "search_results" not in st.session_state:
        st.session_state.search_results = []
    if "search_error" not in st.session_state:
        st.session_state.search_error = None
    if "keyword_box" not in st.session_state:
        st.session_state.keyword_box = ""
    if "ocr_time_seconds" not in st.session_state:
        st.session_state.ocr_time_seconds = 0.0
    if "ocr_success" not in st.session_state:
        st.session_state.ocr_success = False
    if "search_region" not in st.session_state:
        st.session_state.search_region = "vn-vi"
    if "ocr_model_type" not in st.session_state:
        st.session_state.ocr_model_type = "mobile"
    if "used_gemini_fallback" not in st.session_state:
        st.session_state.used_gemini_fallback = False


init_session_state()

def on_ocr_model_change() -> None:
    """Khi đổi mô hình OCR, xóa file_id để hệ thống tự động quét lại ảnh với mô hình mới."""
    st.session_state.current_file_id = None


OCR_MODEL_LABELS = {
    "mobile": "⚡ Flash (Tốc độ nhanh)",
    "medium": "🎯 Standard (Chính xác cao)",
}

OCR_PIPELINE_STEPS = [
    "Bước 1/4: Chuẩn hóa kích thước tối ưu & sửa góc xoay",
    "Bước 2/4: Cân bằng tương phản cục bộ CLAHE & khử nhiễu",
    "Bước 3/4: Nhận diện chữ (OCR) & bóc tách từ khóa",
    "Bước 4/4: Tra cứu thông tin sản phẩm trên Internet",
]

SEARCH_PIPELINE_STEPS = [
    "Bước 1/2: Chuẩn hóa từ khóa & kết nối máy chủ tra cứu",
    "Bước 2/2: Trích xuất & lọc liên kết sản phẩm",
]


def render_execution_steps(
    placeholder,
    steps: list[str],
    current_step: int,
    progress_pct: int,
    status_text: str,
) -> None:
    """Hiển thị thanh tiến trình và danh sách từng bước thực hiện theo thời gian thực."""
    with placeholder.container():
        st.progress(progress_pct, text=status_text)
        lines = []
        for idx, step_title in enumerate(steps):
            if idx < current_step:
                lines.append(f"- ✅ {step_title}")
            elif idx == current_step:
                lines.append(f"- ⏳ **{step_title}** — *{status_text}*")
            else:
                lines.append(f"- ⬜ {step_title}")
        st.markdown("\n".join(lines))

# ==============================================================================
# THANH BÊN (SIDEBAR) CẤU HÌNH & TĂNG TỐC HỆ THỐNG
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Cấu hình hệ thống")
    current_model_label = OCR_MODEL_LABELS.get(st.session_state.ocr_model_type, st.session_state.ocr_model_type)
    st.info(f"Mô hình đang hoạt động:\n\n**{current_model_label}**")

    st.markdown("---")
    st.markdown(
        """
        **💡 Tối hóa hiệu năng & Độ chính xác:**
        - **Mô hình Flash:** Giảm một phần chính xác tối ưu hóa tốc độ, phù hợp cho ảnh đẹp.
        - **Nhận diện ảnh khó:** Tự động tăng cường phân tích khi ảnh mờ, nghiêng hoặc ánh sáng phức tạp, hoạt động tốt ở mô hình Standard.
        - **Đa luồng tìm kiếm:** Truy vấn song song khu vực và toàn cầu bằng cách thực thi đa luồng các tác vụ.
        - **Lọc thông minh:** Tự động loại bỏ trang rác, chỉ giữ các trang sản phẩm & mua sắm còn hoạt động.
        """
    )

# ==============================================================================
# PHẦN HEADER
# ==============================================================================
st.markdown(
    """
    <div class="hero-header">
        <div class="main-title">
            <span>🧸</span>
            <span class="main-title-text">Toy Box Searcher</span>
        </div>
        <div class="sub-title">
            Hệ thống thông minh nhận diện chữ trên bao bì đồ chơi (PaddleOCR 3.x),
            trích xuất thương hiệu &amp; mã SKU, và tra cứu sản phẩm theo khu vực địa lý.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# KHUNG TÙY CHỌN MÔ HÌNH AI NHẬN DIỆN (HIỂN THỊ RÕ RÀNG TRỰC TIẾP TRÊN TRANG CHÍNH)
# ==============================================================================
with st.container():
    st.markdown("##### ⚙️ Tùy chọn mô hình nhận diện (OCR Model):")
    st.radio(
        "Mô hình OCR nhận diện chữ:",
        options=["mobile", "medium"],
        format_func=lambda m: OCR_MODEL_LABELS.get(m, m),
        key="ocr_model_type",
        on_change=on_ocr_model_change,
        horizontal=True,
        label_visibility="collapsed",
        help="⚡ Flash: Nhẹ và nhanh hơn ~7 lần, thời gian chỉ ~0.7s. 🎯 Standard: Độ chính xác và chi tiết cao nhất.",
    )
    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# KHUNG TẢI ẢNH (FILE UPLOADER) & THANH TIẾN TRÌNH BIẾN MẤT TỰ ĐỘNG
# ==============================================================================
uploaded_file = st.file_uploader(
    "Tải lên hình ảnh hộp đồ chơi của bạn (hỗ trợ JPG, JPEG, PNG):",
    type=["jpg", "jpeg", "png"],
    help="Hãy chọn ảnh chụp rõ nét bề mặt hộp đồ chơi hoặc mặt trước chứa logo và mã sản phẩm.",
)

# Vùng chứa thanh tiến trình động: hiển thị trong lúc xử lý và BIẾN MẤT HOÀN TOÀN khi hoàn thành
progress_placeholder = st.empty()

# 1. Trường hợp người dùng xóa ảnh đã tải (ấn dấu X hoặc hủy upload)
if uploaded_file is None:
    if st.session_state.current_file_id is not None:
        reset_app_data()
        st.rerun()

# 2. Trường hợp có ảnh được tải lên
if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"

    # Khi bắt đầu up ảnh MỚI: XÓA NGAY TOÀN BỘ DỮ LIỆU VÀ KẾT QUẢ CŨ
    if st.session_state.current_file_id != file_id:
        # Xóa sạch trạng thái cũ để không lưu vết ảnh trước
        st.session_state.image_original_bgr = None
        st.session_state.image_enhanced_bgr = None
        st.session_state.raw_texts = []
        st.session_state.ocr_boxes = []
        st.session_state.final_keyword = ""
        st.session_state.search_results = []
        st.session_state.search_error = None
        st.session_state.keyword_box = ""

        try:
            start_time = time.time()
            render_execution_steps(
                progress_placeholder,
                OCR_PIPELINE_STEPS,
                current_step=0,
                progress_pct=15,
                status_text="🖼️ Đang chuẩn hóa kích thước tối ưu & sửa góc xoay...",
            )

            # 1. Đọc ảnh từ Streamlit UploadedFile vào PIL
            image_pil = Image.open(uploaded_file)

            # 2. Tiền xử lý: Chuẩn hóa kích thước thông minh (max 960px) & sửa góc xoay
            image_orig_bgr = normalize_image(image_pil)

            render_execution_steps(
                progress_placeholder,
                OCR_PIPELINE_STEPS,
                current_step=1,
                progress_pct=35,
                status_text="✨ Đang cân bằng tương phản cục bộ CLAHE & khử nhiễu...",
            )

            # 3. Tiền xử lý: Tăng cường tương phản cục bộ CLAHE & làm nét nhẹ
            image_enh_bgr = preprocess_image(image_orig_bgr)

            # 4. Trích xuất chữ OCR & từ khóa tìm kiếm (kèm callback cập nhật tiến độ)
            def update_ocr_progress(pct: int, msg: str) -> None:
                render_execution_steps(
                    progress_placeholder,
                    OCR_PIPELINE_STEPS,
                    current_step=2,
                    progress_pct=pct,
                    status_text=msg,
                )

            # Xác định ngưỡng độ tin cậy: Flash lấy trên 85% (0.85), Standard lấy trên 95% (0.95)
            active_conf_thresh = (
                0.85 if st.session_state.ocr_model_type == "mobile" else 0.95
            )

            raw_texts, final_keyword, used_gemini = extract_text_and_keywords(
                image_orig_bgr,
                image_enh_bgr,
                min_keyword_conf=active_conf_thresh,
                progress_callback=update_ocr_progress,
                model_type=st.session_state.ocr_model_type,
            )

            elapsed_time = time.time() - start_time

            # 5. Lưu kết quả xử lý ảnh & OCR vào session_state
            st.session_state.current_file_id = file_id
            st.session_state.image_original_bgr = image_orig_bgr
            st.session_state.image_enhanced_bgr = image_enh_bgr
            st.session_state.raw_texts = raw_texts
            st.session_state.ocr_boxes = get_last_ocr_boxes()
            st.session_state.final_keyword = final_keyword
            st.session_state.used_gemini_fallback = used_gemini
            # ĐỒNG BỘ TRỰC TIẾP VÀO KEY CỦA WIDGET để ô tìm kiếm tự động đổi sang từ khóa mới
            st.session_state.keyword_box = final_keyword
            st.session_state.ocr_time_seconds = elapsed_time
            st.session_state.ocr_success = bool(raw_texts)

            # 6. Tự động tìm kiếm nếu đã trích xuất được từ khóa hợp lệ
            if final_keyword:
                render_execution_steps(
                    progress_placeholder,
                    OCR_PIPELINE_STEPS,
                    current_step=3,
                    progress_pct=95,
                    status_text=f"🌐 Đang tra cứu '{final_keyword}' trên Internet...",
                )
                st.session_state.search_results = search_toy_info(
                    final_keyword,
                    max_results=5,
                    region=st.session_state.search_region,
                )
                st.session_state.search_error = get_last_search_error()
            else:
                st.session_state.search_results = []
                st.session_state.search_error = None

        except Exception as e:
            st.error(f"Đã xảy ra lỗi trong quá trình xử lý ảnh: {e}")
        finally:
            # QUAN TRỌNG: Thanh tiến độ biến mất hoàn toàn ngay sau khi hoàn thành
            progress_placeholder.empty()

# ==============================================================================
# HIỂN THỊ KẾT QUẢ KHI ĐÃ CÓ DỮ LIỆU TRONG SESSION STATE
# ==============================================================================
if st.session_state.image_original_bgr is not None:
    col_left, col_right = st.columns([1, 1], gap="medium")

    # --------------------------------------------------------------------------
    # CỘT TRÁI: HIỂN THỊ HÌNH ẢNH SO SÁNH
    # --------------------------------------------------------------------------
    with col_left:
        st.subheader("🖼️ Hình ảnh phân tích")

        # Sử dụng st.tabs để người dùng so sánh ảnh gốc, ảnh tăng cường và ảnh khoanh vùng chữ OCR
        tab_original, tab_enhanced, tab_boxes = st.tabs(
            ["Ảnh gốc chuẩn hóa", "Ảnh tăng cường", "Khoanh vùng chữ OCR"]
        )

        with tab_original:
            # Chuyển BGR -> RGB để hiển thị đúng màu trong Streamlit
            rgb_orig = cv2.cvtColor(
                st.session_state.image_original_bgr, cv2.COLOR_BGR2RGB
            )
            h, w = rgb_orig.shape[:2]
            st.image(
                rgb_orig,
                caption=f"Ảnh chuẩn hóa (Kích thước: {w}x{h}px)",
                use_container_width=True,
            )

        with tab_enhanced:
            rgb_enh = cv2.cvtColor(
                st.session_state.image_enhanced_bgr, cv2.COLOR_BGR2RGB
            )
            st.image(
                rgb_enh,
                caption="Ảnh tăng cường đã khử nhiễu",
                use_container_width=True,
            )

        with tab_boxes:
            boxed_bgr = st.session_state.image_original_bgr.copy()
            img_h, img_w = boxed_bgr.shape[:2]
            ocr_boxes = st.session_state.get("ocr_boxes", [])
            active_thresh = (
                0.85 if st.session_state.ocr_model_type == "mobile" else 0.95
            )
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.65, min(0.95, img_w / 1050.0))
            font_thick = 2

            if ocr_boxes:
                def _rects_overlap(
                    r1: tuple[int, int, int, int],
                    r2: tuple[int, int, int, int],
                    pad: int = 3,
                ) -> bool:
                    return not (
                        r1[2] + pad <= r2[0]
                        or r2[2] + pad <= r1[0]
                        or r1[3] + pad <= r2[1]
                        or r2[3] + pad <= r1[1]
                    )

                def _clamp_rect(rx1: int, ry1: int, rw: int, rh: int) -> tuple[int, int, int, int]:
                    cx1 = max(0, min(rx1, max(0, img_w - rw - 1)))
                    cy1 = max(0, min(ry1, max(0, img_h - rh - 1)))
                    return (cx1, cy1, min(img_w - 1, cx1 + rw), min(img_h - 1, cy1 + rh))

                sorted_boxes = sorted(
                    [it for it in ocr_boxes if len(it.get("box", [])) == 4],
                    key=lambda it: (int(it["box"][1]), int(it["box"][0])),
                )

                # Vẽ tất cả khung trước để khung không cắt ngang chữ nhãn
                label_queue: list[tuple[str, tuple[int, int, int], tuple[int, int, int], int, int, int, int]] = []
                for item in sorted_boxes:
                    x1, y1, x2, y2 = [int(v) for v in item["box"]]
                    score = float(item.get("score", 0.0))
                    txt = str(item.get("text", "")).strip()
                    is_ok = score >= active_thresh
                    box_color = (80, 220, 100) if is_ok else (0, 195, 255)
                    badge_bg = (20, 95, 45) if is_ok else (15, 85, 165)

                    cv2.rectangle(boxed_bgr, (x1, y1), (x2, y2), (0, 0, 0), 4)
                    cv2.rectangle(boxed_bgr, (x1, y1), (x2, y2), box_color, 2)

                    label_ascii = txt.encode("ascii", errors="ignore").decode("ascii").strip()
                    if label_ascii:
                        label_queue.append((label_ascii, box_color, badge_bg, x1, y1, x2, y2))

                placed_rects: list[tuple[int, int, int, int]] = []
                pad_x, pad_y = 6, 4
                for label_ascii, box_color, badge_bg, x1, y1, x2, y2 in label_queue:
                    (tw, th), _ = cv2.getTextSize(label_ascii, font, font_scale, font_thick)
                    bw = tw + pad_x * 2
                    bh = th + pad_y * 2

                    # Tạo danh sách vị trí ứng viên theo thứ tự ưu tiên, tránh đè lên nhãn đã đặt
                    candidates: list[tuple[int, int, int, int]] = [
                        _clamp_rect(x1, y1 - bh - 3, bw, bh),
                        _clamp_rect(x1, y2 + 3, bw, bh),
                        _clamp_rect(x1 + 2, y1 + 2, bw, bh),
                    ]
                    step_y = bh + 4
                    for k in range(1, 8):
                        candidates.append(_clamp_rect(x1, y1 - bh - 3 - k * step_y, bw, bh))
                        candidates.append(_clamp_rect(x1, y2 + 3 + k * step_y, bw, bh))
                        candidates.append(_clamp_rect(x2 + 4, y1 + (k - 1) * step_y, bw, bh))

                    chosen_rect = candidates[0]
                    for cand in candidates:
                        if not any(_rects_overlap(cand, pr) for pr in placed_rects):
                            chosen_rect = cand
                            break

                    placed_rects.append(chosen_rect)
                    bg_x1, bg_y1, bg_x2, bg_y2 = chosen_rect

                    cv2.rectangle(boxed_bgr, (bg_x1, bg_y1), (bg_x2, bg_y2), badge_bg, -1)
                    cv2.rectangle(boxed_bgr, (bg_x1, bg_y1), (bg_x2, bg_y2), box_color, 1)

                    text_org = (bg_x1 + pad_x, bg_y2 - pad_y - 1)
                    cv2.putText(
                        boxed_bgr, label_ascii, text_org, font, font_scale, (0, 0, 0), font_thick + 2, cv2.LINE_AA
                    )
                    cv2.putText(
                        boxed_bgr, label_ascii, text_org, font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA
                    )
            rgb_boxed = cv2.cvtColor(boxed_bgr, cv2.COLOR_BGR2RGB)
            st.image(
                rgb_boxed,
                caption=f"Vị trí các vùng chữ đã quét ({len(ocr_boxes)} vùng) — Xanh: đạt ngưỡng | Cam: dưới ngưỡng",
                use_container_width=True,
            )

    # --------------------------------------------------------------------------
    # CỘT PHẢI: TỪ KHÓA, BẢNG OCR & KẾT QUẢ TÌM KIẾM
    # --------------------------------------------------------------------------
    with col_right:
        st.subheader("🔍 Trích xuất từ khóa & Tra cứu")

        # Ngưỡng độ tin cậy hiển thị theo mô hình đang chọn (Mobile: 85%, Medium: 95%)
        conf_threshold = (
            0.85 if st.session_state.ocr_model_type == "mobile" else 0.95
        )
        conf_label = "85%" if st.session_state.ocr_model_type == "mobile" else "95%"

        # Hiển thị thông báo trạng thái độ tin cậy và kết quả quét
        if not st.session_state.ocr_success:
            st.error(
                "❌ **Không quét được kết quả!** Không phát hiện thấy chữ nào trên hình ảnh này.\n\n"
                "*Nguyên nhân thường gặp:* Ảnh quá mờ, góc chụp bị khuất, lóa sáng bề mặt vỏ hộp hoặc không có chữ.\n\n"
                "👉 **Bạn có thể tự nhập từ khóa tên đồ chơi vào ô dưới đây để tra cứu ngay lập tức!**"
            )
        elif not st.session_state.final_keyword:
            st.warning(
                f"⚠️ Đã quét được {len(st.session_state.raw_texts)} dòng chữ, nhưng **không có từ khóa nào đạt độ tin cậy trên {conf_label}** "
                "(chữ bị mờ hoặc nét không đủ rõ ràng để đảm bảo chính xác).\n\n"
                "👉 Bạn hãy nhập từ khóa tên đồ chơi vào ô dưới đây để tra cứu!"
            )
        else:
            time_str = f"{st.session_state.ocr_time_seconds:.2f}s"
            mode_tag = "Flash ⚡" if st.session_state.ocr_model_type == "mobile" else "Standard 🎯"
            badge_text = f"⚡ Thời gian quét: {time_str} ({mode_tag}) | Trích xuất từ khóa đạt độ tin cậy > {conf_label}"

            st.markdown(
                f'<div class="speed-badge">{badge_text}</div>',
                unsafe_allow_html=True,
            )
            st.caption("⚡ Phân tích nhận diện hình ảnh hoàn tất")

        # Ô nhập từ khóa: Gắn trực tiếp với key='keyword_box' để tự động cập nhật khi đổi ảnh
        keyword_input = st.text_input(
            "Từ khóa tìm kiếm (bạn có thể tự do chỉnh sửa nếu cần):",
            key="keyword_box",
            help=f"Từ khóa tự động tổng hợp từ Thương hiệu, Mã SKU và Dòng sản phẩm (độ tin cậy > {conf_label}).",
        )

        # Chọn khu vực tra cứu theo vị trí địa lý
        col_reg, col_btn = st.columns([1, 1])
        with col_reg:
            region_map = {
                "Việt Nam": "vn-vi",
                "Toàn cầu": "wt-wt",
            }
            selected_region_label = st.selectbox(
                "Khu vực tìm kiếm:",
                options=list(region_map.keys()),
                index=0,
                help="Chọn khu vực ưu tiên tìm kiếm.",
            )
            chosen_region = region_map[selected_region_label]
            st.session_state.search_region = chosen_region

        with col_btn:
            st.markdown(
                "<div style='height: 27px;'></div>", unsafe_allow_html=True
            )
            search_button = st.button("🔎 Tìm kiếm lại", use_container_width=True)

        # Thanh tiến độ tìm kiếm (hiển thị khi đang tìm và biến mất khi hoàn thành)
        search_progress_placeholder = st.empty()

        if search_button:
            current_kw = st.session_state.keyword_box.strip()
            if current_kw:
                # Đảm bảo từ khóa luôn kết thúc bằng TOYS hoặc toys
                kw_tokens = current_kw.split()
                if kw_tokens and kw_tokens[-1].lower() != "toys":
                    if kw_tokens[-1].lower() == "toy":
                        kw_tokens[-1] = kw_tokens[-1] + ("S" if kw_tokens[-1].isupper() else "s")
                    else:
                        kw_tokens.append("TOYS" if current_kw.isupper() else "toys")
                    current_kw = " ".join(kw_tokens).strip()
                    st.session_state.keyword_box = current_kw

                try:
                    render_execution_steps(
                        search_progress_placeholder,
                        SEARCH_PIPELINE_STEPS,
                        current_step=0,
                        progress_pct=30,
                        status_text=f"🌐 Đang kết nối máy chủ tra cứu '{current_kw}'...",
                    )
                    time.sleep(0.04)
                    render_execution_steps(
                        search_progress_placeholder,
                        SEARCH_PIPELINE_STEPS,
                        current_step=1,
                        progress_pct=70,
                        status_text="🔍 Đang trích xuất liên kết...",
                    )
                    # Gọi hàm tìm kiếm từ search_engine theo khu vực đã chọn
                    st.session_state.search_results = search_toy_info(
                        current_kw,
                        max_results=5,
                        region=chosen_region,
                    )
                    st.session_state.search_error = get_last_search_error()
                finally:
                    # QUAN TRỌNG: Thanh tiến trình biến mất hoàn toàn khi tìm kiếm xong
                    search_progress_placeholder.empty()
            else:
                st.warning("Vui lòng nhập từ khóa trước khi bấm tìm kiếm.")

        st.markdown("---")

        # Expander hiển thị toàn bộ văn bản thô OCR kèm độ tin cậy
        with st.expander(
            f"📄 Xem toàn bộ văn bản thô OCR quét được ({len(st.session_state.raw_texts)} dòng)"
        ):
            if st.session_state.raw_texts:
                table_data = [
                    {
                        "STT": idx + 1,
                        "Văn bản nhận diện": text,
                        "Độ tin cậy (Confidence)": f"{conf * 100:.1f}%",
                        "Trạng thái": (
                            f"✅ Đạt chuẩn (>{conf_label})"
                            if conf >= conf_threshold
                            else f"⚠️ Dưới {conf_label} (Bỏ qua)"
                        ),
                    }
                    for idx, (text, conf) in enumerate(st.session_state.raw_texts)
                ]
                df_texts = pd.DataFrame(table_data)
                st.dataframe(df_texts, use_container_width=True, hide_index=True)
            else:
                st.info("Không có dòng chữ nào được nhận diện từ ảnh này.")

        st.markdown("### 🌐 Kết quả tra cứu thông tin")

        # Hiển thị huy hiệu khu vực đang tra cứu
        st.markdown(
            f'<div class="region-badge">📍 Khu vực tìm kiếm: {selected_region_label}</div>',
            unsafe_allow_html=True,
        )

        # Hiển thị thông báo cảnh báo nếu có lỗi kết nối mạng
        if st.session_state.search_error:
            st.warning(f"⚠️ {st.session_state.search_error}")

        # Hiển thị danh sách kết quả tìm kiếm dạng thẻ
        results = st.session_state.search_results
        if results:
            for idx, res in enumerate(results, start=1):
                title = res.get("title", "Không có tiêu đề")
                href = res.get("href", "#")
                body = res.get("body", "Không có mô tả.")
                domain = extract_domain(href)

                card_html = f"""
                <div class="result-card">
                    <span class="domain-badge">{domain}</span><br/>
                    <a class="result-title" href="{href}" target="_blank" rel="noopener noreferrer">
                        {idx}. {title} ↗
                    </a>
                    <div class="result-body">{body}</div>
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)
        else:
            current_active_kw = st.session_state.get("keyword_box", "").strip()
            if current_active_kw:
                st.info(
                    "💡 Chưa tìm thấy bài viết cụ thể qua bộ quét tự động. "
                    "Bạn có thể thử chỉnh sửa lại từ khóa ở ô trên và nhấn 'Tìm kiếm lại'!"
                )
            else:
                st.info("Hãy nhập từ khóa và nhấn 'Tìm kiếm lại' để tra cứu.")
else:
    # Giao diện chào mừng khi chưa upload ảnh
    st.info(
        "👋 Chào mừng bạn! Hãy tải lên một bức ảnh chụp hộp đồ chơi ở khung trên để bắt đầu."
    )
