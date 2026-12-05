"""
Module: search_engine.py
Mục đích: Tìm kiếm thông tin sản phẩm đồ chơi trên Internet bằng thư viện ddgs (DuckDuckGo Search)
          tối ưu hóa theo khu vực (Việt Nam vn-vi / Toàn cầu wt-wt), tự động lọc từ rác OCR,
          LUÔN THÊM TỪ KHÓA ĐỒ CHƠI ("toy" hoặc "đồ chơi") vào truy vấn tìm kiếm để tập trung hoàn toàn
          vào sản phẩm đồ chơi thực tế, LOẠI BỎ 100% CÁC TRANG NGOÀI LỀ (Wikipedia, Fandom wiki, từ điển).
Tác giả: Senior Computer Vision Engineer & Python Developer
Môi trường: Python 3.11.9, ddgs 9.x, Streamlit 1.x
"""

import logging
import os
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Optional
import requests
import streamlit as st

# ==============================================================================
# TẮT LOG CẢNH BÁO CỦA DDGS
# ==============================================================================
logging.getLogger("ddgs").setLevel(logging.ERROR)

# ==============================================================================
# VÁ LỖI DNS TRÊN WINDOWS CHO PRIMP (HTTP CLIENT CỦA DDGS)
# ==============================================================================
try:
    import primp
    import ddgs.http_client

    _orig_http_init = ddgs.http_client.HttpClient.__init__

    def _patched_http_init(self, proxy=None, timeout=6, *, verify=True):
        self.client = primp.Client(
            proxy=proxy,
            timeout=timeout,
            dns_resolver="system",  # Ép dùng Win32 OS DNS resolver để loại bỏ lỗi timeout DNS
            impersonate="random",
            impersonate_os="random",
            verify=verify if isinstance(verify, bool) else True,
            ca_cert_file=verify if isinstance(verify, str) else None,
        )

    ddgs.http_client.HttpClient.__init__ = _patched_http_init
except Exception:
    pass

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

# Bộ từ điển thuật ngữ đồ chơi phổ biến để chấm điểm ưu tiên từ khóa tìm kiếm
TOY_VOCABULARY = {
    # Thuật ngữ chung
    "toy", "toys", "đồ", "chơi", "do", "choi", "đồchơi", "playset", "kit", "pack",
    # Thương hiệu & dòng phổ biến
    "lego", "hot", "wheels", "hotwheels", "hotwheel", "barbie", "bandai",
    "gundam", "transformers", "hasbro", "mattel", "fisher", "price", "nerf",
    "playmobil", "funko", "tomica", "disney", "marvel", "pokemon", "tamiya",
    "beybladex", "beyblade", "takara", "tomy",
    "kyosho", "matchbox", "majorette", "maisto", "bburago", "sluban", "pop", "mart",
    "zuru", "x-shot", "schleich", "crayola", "spin", "master",
    # Loại phương tiện
    "car", "cars", "truck", "trucks", "train", "trains", "plane", "planes",
    "vehicle", "vehicles", "racing", "speed", "hypercar", "supercar", "muscle",
    "convertible", "suv", "motorcycle", "helicopter", "submarine", "spaceship",
    "crawler", "trailer", "loader", "excavator", "bulldozer", "forklift", "hauler",
    # Loại sản phẩm & Đồ chơi mô hình
    "robot", "robots", "series", "diy", "construction", "builder", "builders",
    "building", "city", "police", "fire", "action", "figure", "figures",
    "blocks", "block", "brick", "bricks", "model", "diecast", "scale", "track",
    "rc", "remote", "control", "drone", "puzzle", "game", "monster", "diorama",
    "blaster", "launcher", "plush", "stuffed", "statue", "bust", "blind", "box",
    "mystery", "collectible", "collectibles", "collection", "mecha", "gunpla",
    # Phiên bản & Thuật ngữ giá trị
    "edition", "anniversary", "exclusive", "limited", "collector", "chase",
    "metallic", "vintage", "retro", "special", "premium",
    # Tiếng Việt
    "xe", "lap", "rap", "mo", "hinh", "dieu", "khien", "bup", "be", "nguoi",
    "nhen", "sieu", "nhan", "xe dua", "hop mu", "robot bien hinh"
}

# Bộ từ điển thương hiệu xe, siêu anh hùng, anime & giấy phép nhượng quyền nổi tiếng
AUTOMOTIVE_LICENSES = {
    "porsche", "ferrari", "lamborghini", "mclaren", "bugatti", "bmw", "mercedes",
    "audi", "volkswagen", "vw", "nissan", "toyota", "honda", "mazda", "subaru",
    "mitsubishi", "suzuki", "lexus", "ford", "chevrolet", "chevy", "dodge", "jeep",
    "chrysler", "plymouth", "pontiac", "cadillac", "shelby", "viper", "corvette",
    "mustang", "camaro", "challenger", "charger", "skyline", "supra", "gtr",
    "impreza", "lancer", "silvia", "miata", "countach", "aventador", "huracan",
    "laferrari", "chiron", "veyron", "senna", "defender", "wrangler", "bronco",
    "aston", "martin", "pagani", "koenigsegg", "alfa", "romeo", "maserati",
    "bentley", "rolls", "royce", "lotus", "jaguar", "land", "rover", "tesla",
    "ducati", "kawasaki", "yamaha", "harley", "davidson", "datsun",
}

HEAVY_MACHINERY_LICENSES = {
    "caterpillar", "cat", "deere", "volvo", "liebherr", "komatsu", "jcb",
    "mack", "kenworth", "peterbilt", "scania", "claas", "bobcat", "kubota", "hitachi",
}

POP_CULTURE_LICENSES = {
    # Siêu anh hùng & Điện ảnh
    "batman", "superman", "spiderman", "spider", "ironman", "avengers", "thor",
    "hulk", "deadpool", "wolverine", "venom", "thanos", "joker", "harley",
    "quinn", "batmobile", "mandalorian", "grogu", "vader", "stormtrooper",
    "optimus", "prime", "bumblebee", "megatron", "starscream", "grimlock",
    "frozen", "elsa", "mickey", "stitch", "mcqueen", "buzz", "lightyear",
    "hogwarts", "minions", "peppa", "bluey", "cocomelon", "ultraman", "godzilla",
    # Game & Anime / Manga
    "nintendo", "sega", "capcom", "playstation", "xbox", "warhammer", "amiibo",
    "mario", "luigi", "zelda", "kirby", "splatoon", "metroid", "sonic",
    "minecraft", "roblox", "fortnite", "genshin", "honkai", "valorant", "halo",
    "pikachu", "charizard", "mewtwo", "eevee", "gengar", "lucario", "rayquaza",
    "goku", "vegeta", "gohan", "broly", "frieza", "piccolo", "trunks",
    "luffy", "zoro", "sanji", "nami", "chopper", "shanks",
    "naruto", "sasuke", "kakashi", "itachi", "tanjiro", "nezuko", "gojo",
    "evangelion", "miku", "cinnamoroll", "kuromi", "melody", "pompompurin",
    "pochacco", "rilakkuma", "chiikawa", "mofusand",
    "zaku", "barbatos", "exia", "sazabi", "unicorn", "aerial",
}

HIGH_VALUE_LICENSES = AUTOMOTIVE_LICENSES | HEAVY_MACHINERY_LICENSES | POP_CULTURE_LICENSES

def _norm_ocr_brand(t: str) -> str:
    """Chuẩn hóa ký tự số bị nhầm thành chữ trong thương hiệu: 0->O, 1->I, 5->S, 8->B."""
    return t.translate(str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"}))


_LAST_SEARCH_ERROR: Optional[str] = None


def get_last_search_error() -> Optional[str]:
    """Lấy thông điệp lỗi của lần tìm kiếm gần nhất (nếu có)."""
    global _LAST_SEARCH_ERROR
    return _LAST_SEARCH_ERROR


def is_irrelevant_entry(url: str, title: str, body: str = "") -> bool:
    """
    Kiểm tra và LOẠI BỎ TRIỆT ĐỂ các trang thông tin ngoài lề:
    - Bách khoa toàn thư: Wikipedia, Wikimedia, Wiktionary, Wikibooks
    - Wiki cộng đồng không bán hàng: Fandom, Wikia
    - Từ điển ngữ pháp & giải nghĩa từ: Dictionary, Cambridge, Merriam-Webster, Glosbe, Reverso...
    - Trang tra cứu mã vạch rác: barcodelookup, upcitemdb...
    - Trang hình ảnh wallpaper thuần túy không có thông tin sản phẩm: pinterest, wallpaperflare...
    - Trang tin tức/bài viết không liên quan đến sản phẩm/đồ chơi
    """
    u = (url or "").lower()
    t = (title or "").lower()

    # 1. Wikipedia & các dự án Wikimedia
    if any(wiki in u for wiki in ["wikipedia.org", "wikimedia.org", "wiktionary.org", "wikibooks.org"]):
        return True
    if "wikipedia" in t or "bách khoa toàn thư" in t:
        return True

    # 2. Fandom & Wikia (thường là wiki cốt truyện phim/game dài dòng ngoài lề)
    if any(fan in u for fan in ["fandom.com", "wikia.org", "wikia.com"]):
        return True

    # 3. Từ điển ngữ pháp, tra từ & giải nghĩa từ
    if any(dict_site in u for dict_site in [
        "dictionary.com", "merriam-webster.com", "cambridge.org",
        "collinsdictionary.com", "glosbe.com", "tr-ex.me", "vdict.com",
        "soha.vn", "linguee.com", "reverso.net", "oxfordlearnersdictionaries.com"
    ]):
        return True
    if any(phrase in t for phrase in ["nghĩa là gì", "định nghĩa", "từ điển", "dictionary", "dịch tiếng"]):
        return True

    # 4. Trang tra cứu mã vạch tự động không có thông tin chi tiết
    if any(bc in u for bc in ["barcodelookup.com", "upcitemdb.com", "barcodable.com", "upcindex.com", "buycott.com"]):
        return True

    # 5. Trang hình ảnh / hướng dẫn tự chế / link quảng cáo / trang yêu cầu đăng nhập mới xem được (Shopee, Facebook)
    if any(img_site in u for img_site in [
        "pinterest.com", "wallpaperflare.com", "freepik.com", "shutterstock.com",
        "wikihow.com", "instructables.com", "bing.com/aclick", "googleadservices.com", "doubleclick.net",
        "shopee.vn", "shopee.com", "facebook.com", "fb.com", "fb.watch", "shopee.co.th", "instagram.com"
    ]):
        return True

    return False


def extract_smart_query(raw_keyword: str, max_words: int = 4, region: str = "vn-vi") -> str:
    """
    Trích xuất từ khóa thông minh có chọn lọc:
    - Ưu tiên thương hiệu (35đ), SKU (30đ), dòng sản phẩm (25đ), từ vựng đồ chơi (15đ).
    - Loại bỏ hoàn toàn các từ rác do OCR sinh ra.
    - ĐẶC BIỆT: LUÔN TỰ ĐỘNG THÊM TỪ KHÓA ĐỒ CHƠI ("toy" hoặc "đồ chơi") vào câu truy vấn
      để công cụ tìm kiếm tập trung 100% vào sản phẩm đồ chơi, loại bỏ các kết quả xe thật/ngoài lề.

    Args:
        raw_keyword (str): Chuỗi từ khóa quét được từ OCR / Gemini.
        max_words (int): Số lượng từ tối đa cần giữ lại.
        region (str): Khu vực tìm kiếm ("vn-vi" hoặc "wt-wt").

    Returns:
        str: Chuỗi truy vấn đã được tinh lọc và gắn nhãn đồ chơi.
    """
    tokens = re.findall(r"[A-Za-z0-9_-]+", raw_keyword)
    if not tokens:
        return "đồ chơi" if region == "vn-vi" else "toy"

    scored_tokens = []
    has_brand = False

    # Lấy danh sách thương hiệu và dòng sản phẩm chuẩn để so khớp
    try:
        from ocr_extractor import KNOWN_BRANDS, KNOWN_PRODUCT_LINES
        known_brands_set = {b.lower() for b in KNOWN_BRANDS}
        known_lines_set = {l.lower() for l in KNOWN_PRODUCT_LINES}
    except Exception:
        known_brands_set = set()
        known_lines_set = set()

    for t in tokens:
        tl = t.lower()
        has_alpha = bool(re.search(r"[a-zA-Z]", t))
        t_norm = _norm_ocr_brand(t) if has_alpha else t
        tl_norm = t_norm.lower()

        # 0. Lọc bỏ các từ rác / từ dừng pháp lý bao bì / số bắt đầu bằng 0 (0931, 029) / chữ cắt xén dính số (DEAS864)
        if tl in {
            "otte", "lotte", "lottema", "lottem", "mar", "marc", "marque", "marca",
            "asst", "asstd", "batch", "lote", "pat", "patent", "patente", "deposee",
            "registrada", "diecast", "die-cast", "metal", "cast", "pcs", "pieces",
            "ages", "warning", "choking", "parts", "hazard"
        } or re.match(r"^0\d+$", t):
            scored_tokens.append((t, 0))
            continue

        m_glued = re.match(r"^([A-Za-z]{3,})(\d{2,})$", t)
        if m_glued:
            alpha_l = m_glued.group(1).lower()
            if any(
                alpha_l in kw
                for kp in (known_brands_set | known_lines_set)
                for kw in kp.split()
                if len(kw) >= 4
            ):
                scored_tokens.append((t, 0))
                continue

        # 1. Tên thương hiệu đồ chơi hoặc hãng xe / IP bản quyền nổi tiếng (ưu tiên cao nhất - 35đ)
        if (
            tl in known_brands_set
            or tl in HIGH_VALUE_LICENSES
            or tl_norm in HIGH_VALUE_LICENSES
            or tl_norm in known_brands_set
            or tl in {"hotwheels", "hotwheel", "lego", "bandai", "tomica", "mattel"}
        ):
            # Nếu từ bị nhầm ký tự số (như P0RSCHE -> PORSCHE, N1SSAN -> NISSAN, 8ATMAN -> BATMAN)
            actual_word = t_norm if (tl_norm in HIGH_VALUE_LICENSES or tl_norm in known_brands_set) else t
            scored_tokens.append((actual_word, 35))
            has_brand = True
        # 2. Mã sản phẩm / Số hiệu hộp đồ chơi (không bắt đầu bằng 0; 1-3 chữ + 2-5 số hoặc có gạch nối như CX-15, RX-78)
        elif (
            re.match(r"^[1-9]\d{2,5}$", t)
            or re.match(r"^[A-Za-z]{1,3}\d{2,5}[A-Za-z0-9]?$", t)
            or (
                re.match(r"^[A-Za-z0-9]{1,5}(?:[-_][A-Za-z0-9]{1,5})+$", t)
                and re.search(r"[A-Za-z]", t)
                and re.search(r"\d", t)
            )
        ):
            scored_tokens.append((t, 30))
        # 3. Dòng sản phẩm / Series nổi tiếng (Technic, Monster Trucks, etc.)
        elif tl in known_lines_set:
            scored_tokens.append((t, 25))
        # 4. Từ khóa nằm trong từ điển đồ chơi
        elif tl in TOY_VOCABULARY:
            length_bonus = min(len(t), 8)
            scored_tokens.append((t, 15 + length_bonus))
        # 5. Mạo từ / Giới từ thông dụng (không cho chiếm chỗ từ khóa chính)
        elif tl in {"the", "a", "an", "and", "of", "in", "on", "at", "to", "for", "with", "by", "from"}:
            scored_tokens.append((t, 2))
        # 6. Từ tiếng Anh thông thường có nguyên âm hợp lệ (từ dài được điểm cao hơn)
        elif len(t) >= 3 and re.search(r"[aeiouyAEIOUY]", t):
            length_bonus = min(len(t), 10)
            scored_tokens.append((t, 5 + length_bonus))
        else:
            # Từ rác hoặc lỗi chính tả OCR
            scored_tokens.append((t, 1))

    # Lọc bỏ từ rác OCR (điểm <= 1) và GIỮ NGUYÊN THỨ TỰ TỰ NHIÊN CỦA CỤM TỪ
    valid_tokens = [item for item in scored_tokens if item[1] > 1]
    if not valid_tokens:
        valid_tokens = scored_tokens[:max_words]
    elif len(valid_tokens) > max_words:
        top_words_set = set(
            t[0] for t in sorted(valid_tokens, key=lambda x: x[1], reverse=True)[:max_words]
        )
        valid_tokens = [t for t in valid_tokens if t[0] in top_words_set]

    # Chọn từ hợp lệ (loại bỏ từ toy/toys ở giữa để gom ra cuối)
    selected_words = []
    for item in valid_tokens:
        word = item[0]
        if word.lower() not in {"toy", "toys"}:
            selected_words.append(word)
        if len(selected_words) >= max_words:
            break

    # Ghép từ khóa và LUÔN THÊM CHỮ 'toys' (hoặc 'TOYS' nếu cụm từ viết hoa) Ở SAU CÙNG
    if selected_words:
        base_str = " ".join(selected_words)
        toy_suffix = "TOYS" if base_str.isupper() else "toys"
        result_query = f"{base_str} {toy_suffix}"
    else:
        result_query = "toys"

    return result_query.strip()


_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_SOFT_404_MARKERS = (
    "404 not found",
    "page not found",
    "410 gone",
    "this page isn't available",
    "page has expired",
    "sản phẩm không tồn tại",
    "không tìm thấy trang",
    "trang bạn tìm kiếm không tồn tại",
)


def _is_url_alive(url: str, timeout: float = 3.0) -> bool:
    """
    Kiểm tra nhanh URL còn hoạt động hay bị lỗi 404 / 410 / hết hạn / không truy cập được.
    - Trả về False nếu status 404, 410, 451, >= 500, redirect về trang /404, hoặc lỗi kết nối/hết hạn.
    - Giữ lại 403/429 (chống bot của sàn TMĐT) vì liên kết vẫn hoạt động trên trình duyệt người dùng.
    """
    if not url or not url.startswith(("http://", "https://")):
        return False

    try:
        resp = requests.head(
            url, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True
        )
        if resp.status_code in {405, 501, 400, 403}:
            resp = requests.get(
                url,
                headers=_HTTP_HEADERS,
                timeout=timeout,
                allow_redirects=True,
                stream=True,
            )

        status = resp.status_code
        final_url = (resp.url or url).lower()

        if status in {404, 410, 451, 500, 502, 504}:
            resp.close()
            return False

        parsed_path = urllib.parse.urlparse(final_url).path.lower()
        if any(seg in parsed_path for seg in ("/404", "/not-found", "/page-not-found")):
            resp.close()
            return False

        # Kiểm tra soft-404 ở phần đầu HTML nếu là GET trả về 200
        if status == 200 and resp.request.method == "GET":
            try:
                chunk = next(resp.iter_content(chunk_size=4096, decode_unicode=False), b"")
                snippet = chunk.decode("utf-8", errors="ignore").lower()
                if any(marker in snippet for marker in _SOFT_404_MARKERS):
                    resp.close()
                    return False
            except Exception:
                pass

        resp.close()
        return True
    except requests.Timeout:
        # Nhiều trang TMĐT / hãng (LEGO, Shopee, Amazon) treo kết nối từ IP server cloud;
        # không coi timeout là 404 để tránh lọc nhầm link sản phẩm thật.
        return True
    except requests.RequestException:
        return False


_LOCALE_SEG_RE = re.compile(r"^[a-z]{2}(?:-[a-z]{2})?$", re.IGNORECASE)
_QUERY_IGNORE_WORDS = {"toy", "toys", "the", "and", "for", "of", "with", "in", "on", "đồ", "chơi"}


def _score_search_result(item: Dict[str, str], query: str) -> float:
    """
    Chấm điểm mức độ khớp sản phẩm của từng kết quả tìm kiếm:
    - Ưu tiên cao các trang có mã SKU hoặc từ khóa tên sản phẩm trong tiêu đề / URL / mô tả.
    - Phạt nặng các trang chủ (vd: lego.com/en-us, mykingdom.com.vn/) để đẩy trang sản phẩm thật lên đầu.
    """
    url = (item.get("href") or "").lower()
    title = (item.get("title") or "").lower()
    body = (item.get("body") or "").lower()
    title_url = f"{title} {url}"

    q_tokens = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9_-]+", query)
        if len(t) >= 2 and t.lower() not in _QUERY_IGNORE_WORDS
    ]

    score = 0.0
    matched_non_generic = 0
    for tok in q_tokens:
        is_sku = bool(
            re.match(r"^[1-9]\d{3,5}$", tok)
            or re.match(r"^[a-z]{1,4}\d{2,6}$", tok)
            or ("-" in tok and any(c.isdigit() for c in tok))
        )
        if is_sku:
            if tok in title or tok in url:
                score += 45.0
                matched_non_generic += 1
            elif tok in body:
                score += 25.0
                matched_non_generic += 1
        else:
            if tok in title or tok in url:
                score += 15.0
                matched_non_generic += 1
            elif tok in body:
                score += 8.0
                matched_non_generic += 1

    # Phân tích đường dẫn URL để nhận biết trang chủ vs trang sản phẩm chi tiết
    parsed_path = urllib.parse.urlparse(url).path.strip("/")
    segments = [seg for seg in parsed_path.split("/") if seg]
    effective_segments = [s for s in segments if not _LOCALE_SEG_RE.match(s)]

    if len(effective_segments) == 0:
        # Trang chủ gốc (vd: https://www.lego.com/en-us) -> phạt nặng để luôn xếp sau trang sản phẩm
        score -= 120.0
    elif len(effective_segments) <= 2 and any(
        cat in parsed_path for cat in ("themes/", "categories/", "collections/", "brands/")
    ) and matched_non_generic <= 1:
        # Trang danh mục chung không chứa tên/mã sản phẩm cụ thể
        score -= 20.0

    if any(
        marker in url
        for marker in ("/product", "/products", "/p/", "/dp/", "/item/", "/san-pham", "-p-", ".html")
    ):
        score += 15.0

    return score


_GROUNDING_MODELS = ("gemini-flash-latest", "gemini-3.5-flash-lite")


def _get_serper_api_key() -> Optional[str]:
    """Lấy SERPER_API_KEY từ st.secrets hoặc biến môi trường hệ thống."""
    try:
        if hasattr(st, "secrets") and "SERPER_API_KEY" in st.secrets:
            val = st.secrets["SERPER_API_KEY"]
            if val and isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    env_val = os.environ.get("SERPER_API_KEY", "").strip()
    return env_val or None


def _execute_serper_single(
    api_key: str, query: str, gl: str, hl: str, max_results: int
) -> List[Dict[str, str]]:
    """Gọi Serper.dev Google Search API cho một cấu hình quốc gia/ngôn ngữ cụ thể."""
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    payload = {"q": query, "gl": gl, "hl": hl, "num": max_results * 2 + 2}
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers=headers,
            json=payload,
            timeout=8,
        )
        if resp.status_code != 200:
            print(f"[Info] Serper API HTTP {resp.status_code}")
            return []
        data = resp.json()
        organic = data.get("organic", []) or []
    except Exception as err:
        print(f"[Info] Serper API error: {err}")
        return []

    candidates: List[Dict[str, str]] = []
    for item in organic:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        href = str(item.get("link") or "").strip()
        body = str(item.get("snippet") or "").strip()
        if not href or not title:
            continue
        if is_irrelevant_entry(href, title, body):
            continue
        candidates.append({"title": title, "href": href, "body": body})

    if not candidates:
        return []

    scored = [(c, _score_search_result(c, query)) for c in candidates]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    non_homepages = [c for c, sc in scored if sc > -30.0]
    ordered = non_homepages if non_homepages else [c for c, _ in scored]

    top_candidates = ordered[: max_results * 2]
    with ThreadPoolExecutor(max_workers=min(6, len(top_candidates))) as executor:
        alive_flags = list(executor.map(lambda c: _is_url_alive(c["href"]), top_candidates))

    return [c for c, alive in zip(top_candidates, alive_flags) if alive][:max_results]


def _to_vietnamese_query(query: str) -> str:
    """Chuyển hậu tố 'toys'/'toy' sang 'đồ chơi' để Google Việt Nam trả về shop/trang tiếng Việt."""
    tokens = query.strip().split()
    if not tokens:
        return "đồ chơi"
    if tokens[-1].lower() in {"toy", "toys"}:
        tokens[-1] = "đồ chơi"
    else:
        tokens.append("đồ chơi")
    return " ".join(tokens)


def _search_with_serper(
    query: str, region: str, max_results: int
) -> List[Dict[str, str]]:
    """
    Tìm kiếm qua Serper.dev (Google Search API chính thức) phân tách rõ khu vực:
    - 'vn-vi' (Việt Nam): truy vấn tiếng Việt ('... đồ chơi') với gl='vn', hl='vi';
      chỉ bổ sung kết quả quốc tế nếu Việt Nam có dưới 3 kết quả.
    - 'wt-wt' (Toàn cầu): truy vấn tiếng Anh ('... toys') với gl='us', hl='en'.
    """
    api_key = _get_serper_api_key()
    if not api_key:
        return []

    if region == "vn-vi":
        vn_query = _to_vietnamese_query(query)
        res_vn = _execute_serper_single(api_key, vn_query, "vn", "vi", max_results)
        if len(res_vn) >= 3:
            return res_vn
        res_us = _execute_serper_single(api_key, query, "us", "en", max_results)
        return _merge_region_and_global(res_vn, res_us, query, max_results)

    return _execute_serper_single(api_key, query, "us", "en", max_results)


def _resolve_grounding_url(uri: str, timeout: float = 3.0) -> str:
    """Giải mã URL redirect của Google Grounding về URL đích thực tế nếu có thể."""
    if not uri:
        return ""
    if "vertexaisearch.cloud.google.com" not in uri:
        return uri
    try:
        resp = requests.head(uri, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
        final_u = resp.url or uri
        resp.close()
        return final_u
    except requests.RequestException:
        return uri


def _search_with_gemini_grounding(
    query: str, region: str, max_results: int
) -> List[Dict[str, str]]:
    """
    Tìm kiếm bằng Google Search Grounding chính thức thông qua GOOGLE_API_KEY.
    Trả về [] nếu chưa có API key, hết quota (429), hoặc không có kết quả hợp lệ để tự động fallback sang ddgs.
    """
    try:
        from gemini_fallback import get_api_key
        api_key = get_api_key()
    except Exception:
        api_key = None

    if not api_key:
        return []

    region_hint = (
        "Ưu tiên các trang cửa hàng/sản phẩm tại Việt Nam (hoặc quốc tế uy tín nếu không có)."
        if region == "vn-vi"
        else "Prioritize official product pages and reputable toy stores worldwide."
    )
    prompt = (
        f"Search for official product pages and toy store listings for: {query}. "
        f"{region_hint} Provide a brief 1-sentence product summary."
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
    }

    chunks: List[Dict[str, object]] = []
    summary_text = ""
    for model_name in _GROUNDING_MODELS:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        try:
            resp = requests.post(url, json=payload, timeout=12)
            if resp.status_code != 200:
                print(f"[Info] Grounding {model_name} HTTP {resp.status_code}")
                continue
            data = resp.json()
            cand = (data.get("candidates") or [{}])[0]
            parts = cand.get("content", {}).get("parts", [])
            summary_text = " ".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
            chunks = cand.get("groundingMetadata", {}).get("groundingChunks", []) or []
            if chunks:
                break
        except Exception as err:
            print(f"[Info] Grounding {model_name} error: {err}")
            continue

    if not chunks:
        return []

    raw_items: List[Dict[str, str]] = []
    for ch in chunks:
        if not isinstance(ch, dict):
            continue
        w = ch.get("web") or {}
        uri = str(w.get("uri") or "").strip()
        title = str(w.get("title") or "").strip()
        if uri and title:
            raw_items.append({"uri": uri, "title": title})

    if not raw_items:
        return []

    # Giải mã URL redirect song song để lọc trang ngoài lề và chấm điểm chính xác
    with ThreadPoolExecutor(max_workers=min(6, len(raw_items))) as executor:
        resolved_urls = list(executor.map(lambda it: _resolve_grounding_url(it["uri"]), raw_items))

    candidates: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    snippet = (summary_text[:180] + "...") if len(summary_text) > 180 else summary_text

    for it, final_url in zip(raw_items, resolved_urls):
        norm_u = final_url.rstrip("/").lower()
        if not final_url or norm_u in seen_urls:
            continue
        if is_irrelevant_entry(final_url, it["title"], snippet):
            continue
        seen_urls.add(norm_u)
        candidates.append({
            "title": it["title"],
            "href": final_url,
            "body": snippet or f"Kết quả Google Search cho '{query}'.",
        })

    if not candidates:
        return []

    scored = [(c, _score_search_result(c, query)) for c in candidates]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    non_homepages = [c for c, sc in scored if sc > -30.0]
    ordered = non_homepages if non_homepages else [c for c, _ in scored]

    top_candidates = ordered[: max_results * 2]
    with ThreadPoolExecutor(max_workers=min(6, len(top_candidates))) as executor:
        alive_flags = list(executor.map(lambda c: _is_url_alive(c["href"]), top_candidates))

    results = [c for c, alive in zip(top_candidates, alive_flags) if alive]
    return results[:max_results]


def _execute_ddgs_query(query: str, region: str, max_results: int) -> List[Dict[str, str]]:
    """
    Thực thi truy vấn trên DDGS, chấm điểm ưu tiên trang sản phẩm khớp từ khóa/SKU,
    và loại bỏ 100% trang ngoài lề + link lỗi 404/hết hạn.
    """
    candidates: List[Dict[str, str]] = []
    fetch_limit = max_results * 3 + 5
    # ddgs 9.x gặp lỗi DNS 'wt.wikipedia.org' với mã vùng 'wt-wt'; dùng 'us-en' cho tìm kiếm toàn cầu
    ddgs_region = "us-en" if region == "wt-wt" else region

    try:
        with DDGS(timeout=6) as ddgs:
            raw_response = ddgs.text(query, region=ddgs_region, max_results=fetch_limit)
            if raw_response:
                for item in raw_response:
                    if not isinstance(item, dict):
                        continue
                    title = item.get("title") or item.get("name") or ""
                    href = item.get("href") or item.get("url") or item.get("link") or ""
                    body = item.get("body") or item.get("snippet") or item.get("description") or ""

                    # BỎ QUA HOÀN TOÀN CÁC TRANG THÔNG TIN NGOÀI LỀ
                    if is_irrelevant_entry(href, title, body):
                        continue

                    if href and title:
                        candidates.append({
                            "title": str(title).strip(),
                            "href": str(href).strip(),
                            "body": str(body).strip(),
                        })
    except Exception:
        pass

    if not candidates:
        return []

    # Sắp xếp ưu tiên trang chứa từ khóa / mã SKU sản phẩm lên đầu, đẩy trang chủ xuống cuối
    scored = [(c, _score_search_result(c, query)) for c in candidates]
    scored.sort(key=lambda pair: pair[1], reverse=True)

    # Nếu đã có các trang liên quan tới từ khóa/sản phẩm (score > -30), loại bỏ hẳn trang chủ gốc (score <= -40)
    non_homepages = [c for c, sc in scored if sc > -30.0]
    ordered_candidates = non_homepages if non_homepages else [c for c, _ in scored]

    # Kiểm tra song song tình trạng sống (không 404 / hết hạn) trên nhóm ứng viên hàng đầu
    top_candidates = ordered_candidates[: max_results * 2 + 2]
    with ThreadPoolExecutor(max_workers=min(6, len(top_candidates))) as executor:
        alive_flags = list(executor.map(lambda c: _is_url_alive(c["href"]), top_candidates))

    results = [c for c, alive in zip(top_candidates, alive_flags) if alive]
    return results[:max_results]


def _merge_region_and_global(
    res_region: List[Dict[str, str]],
    res_global: List[Dict[str, str]],
    query: str,
    max_results: int,
) -> List[Dict[str, str]]:
    """
    Gộp kết quả khu vực và toàn cầu theo điểm khớp sản phẩm:
    - Kết quả khu vực được cộng ưu tiên nhẹ (+12đ) nếu cùng mức độ liên quan.
    - Tránh trường hợp kết quả khu vực chỉ ra trang chủ/trang rác làm che mất trang sản phẩm thật từ toàn cầu.
    """
    seen_urls: set[str] = set()
    scored_pool: List[tuple[Dict[str, str], float]] = []

    for item in res_region:
        u = item["href"].rstrip("/").lower()
        if u not in seen_urls:
            seen_urls.add(u)
            scored_pool.append((item, _score_search_result(item, query) + 12.0))

    for item in res_global:
        u = item["href"].rstrip("/").lower()
        if u not in seen_urls:
            seen_urls.add(u)
            scored_pool.append((item, _score_search_result(item, query)))

    scored_pool.sort(key=lambda pair: pair[1], reverse=True)
    return [it for it, _ in scored_pool[:max_results]]


@st.cache_data(ttl=1800, show_spinner=False)
def search_toy_info(
    keyword: str, max_results: int = 5, region: str = "vn-vi"
) -> List[Dict[str, str]]:
    """
    Tra cứu thông tin sản phẩm đồ chơi thương mại theo khu vực (KHÔNG LẤY WIKIPEDIA/TRANG NGOÀI LỀ),
    kết hợp đa luồng (ThreadPoolExecutor) để truy vấn đồng thời khu vực chỉ định và toàn cầu:
    1. Tầng 1: Tinh lọc từ khóa thông minh (Smart Query), tự động gắn thêm 'toy'/'đồ chơi'.
    2. Tầng 2: Nới lỏng từ khóa (Relaxed Query) nếu Tầng 1 chưa có kết quả.
    3. Tầng 3: Truy vấn với từ khóa gốc kết hợp nhãn đồ chơi.

    Args:
        keyword (str): Từ khóa quét được từ OCR / Gemini.
        max_results (int): Số lượng kết quả tối đa (mặc định 5).
        region (str): Mã vùng tìm kiếm ('vn-vi' cho Việt Nam, 'wt-wt' cho Toàn cầu).

    Returns:
        List[Dict[str, str]]: Danh sách kết quả sản phẩm/cửa hàng thực tế.
    """
    global _LAST_SEARCH_ERROR
    _LAST_SEARCH_ERROR = None

    if not keyword.strip():
        return []

    # 0A. Tầng 0A (Ưu tiên cao nhất): Google Search API chính thức qua Serper.dev
    smart_query = extract_smart_query(keyword, max_words=5, region=region)
    if smart_query:
        serper_results = _search_with_serper(smart_query, region, max_results)
        if serper_results:
            _LAST_SEARCH_ERROR = None
            return serper_results

    # 0B. Tầng 0B: Google Search Grounding (GOOGLE_API_KEY)
    if smart_query:
        grounding_results = _search_with_gemini_grounding(smart_query, region, max_results)
        if grounding_results:
            _LAST_SEARCH_ERROR = None
            return grounding_results

    # 1. Tầng 1 (Dự phòng ddgs): Tinh lọc từ khóa trọng tâm + Luôn thêm từ khóa đồ chơi
    if smart_query:
        if region != "wt-wt":
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_region = executor.submit(
                    _execute_ddgs_query, smart_query, region, max_results
                )
                future_global = executor.submit(
                    _execute_ddgs_query, smart_query, "wt-wt", max_results
                )
                res_region = future_region.result()
                res_global = future_global.result()

            merged = _merge_region_and_global(res_region, res_global, smart_query, max_results)
            if merged:
                _LAST_SEARCH_ERROR = None
                return merged
        else:
            res_global = _execute_ddgs_query(smart_query, "wt-wt", max_results)
            if res_global:
                _LAST_SEARCH_ERROR = None
                return res_global

    # 2. Tầng 2: Tự động nới lỏng truy vấn với 2 từ cốt lõi nhất nếu Tầng 1 chưa tìm thấy
    relaxed_query = extract_smart_query(keyword, max_words=2, region=region)
    if relaxed_query and relaxed_query != smart_query:
        if region != "wt-wt":
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_region = executor.submit(
                    _execute_ddgs_query, relaxed_query, region, max_results
                )
                future_global = executor.submit(
                    _execute_ddgs_query, relaxed_query, "wt-wt", max_results
                )
                res_region = future_region.result()
                res_global = future_global.result()

            merged = _merge_region_and_global(res_region, res_global, relaxed_query, max_results)
            if merged:
                _LAST_SEARCH_ERROR = None
                return merged
        else:
            res_global = _execute_ddgs_query(relaxed_query, "wt-wt", max_results)
            if res_global:
                _LAST_SEARCH_ERROR = None
                return res_global

    # 3. Tầng 3: Thử tìm kiếm trực tiếp bằng từ khóa gốc kết hợp 'toys' ở sau cùng
    clean_words = [w for w in keyword.split() if len(w) >= 2]
    if clean_words and clean_words[-1].lower() != "toys":
        if clean_words[-1].lower() == "toy":
            clean_words[-1] = clean_words[-1] + "s"
        else:
            clean_words.append("toys")
    clean_original = " ".join(clean_words).strip()
    if clean_original and clean_original != smart_query:
        results = _execute_ddgs_query(clean_original, region="wt-wt", max_results=max_results)
        if results:
            _LAST_SEARCH_ERROR = None
            return results

    _LAST_SEARCH_ERROR = None
    return []


def extract_domain(url: str) -> str:
    """Trích xuất tên miền ngắn gọn từ URL để hiển thị nhãn nguồn tin."""
    try:
        parsed = urllib.parse.urlparse(url)
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc or "Liên kết ngoài"
    except Exception:
        return "Liên kết ngoài"
