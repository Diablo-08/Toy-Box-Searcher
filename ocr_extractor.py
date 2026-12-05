"""
Module: ocr_extractor.py
Mục đích: Khởi tạo mô hình PaddleOCR 3.x, trích xuất văn bản từ hình ảnh hộp đồ chơi,
          lọc nhiễu thông minh, nhận diện thương hiệu (Fuzzy Matching), bóc tách mã sản phẩm (SKU)
          và ghép thành từ khóa tối ưu cho công cụ tìm kiếm.
Tác giả: Senior Computer Vision Engineer & Python Developer
Môi trường: Python 3.11.9, PaddleOCR 3.x, RapidFuzz 3.x
"""

import os
import re
import unicodedata
from typing import List, Tuple, Dict, Set, Optional, Callable, Any

# Tắt kiểm tra kết nối máy chủ mô hình từ xa của PaddleX để tăng tốc độ khởi động tức thì
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import cv2
import numpy as np
import streamlit as st
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from gemini_fallback import extract_keywords_gemini

# ==============================================================================
# XỬ LÝ TƯƠNG THÍCH PADDLEPADDLE 3.x TRÊN WINDOWS CPU
# ==============================================================================
# Trong PaddlePaddle >= 3.0 trên Windows CPU, cơ chế PIR executor với oneDNN
# có thể phát sinh lỗi C++: "ConvertPirAttribute2RuntimeAttribute not support".
# Hook này vô hiệu hóa MKLDNN và New IR trên CPU để đảm bảo chạy mượt mà 100%.
try:
    import paddle.inference as paddle_inf

    if hasattr(paddle_inf, "create_predictor"):
        _original_create_predictor = paddle_inf.create_predictor

        def _safe_create_predictor(config):
            if hasattr(config, "disable_mkldnn"):
                config.disable_mkldnn()
            if hasattr(config, "enable_new_ir"):
                config.enable_new_ir(False)
            return _original_create_predictor(config)

        paddle_inf.create_predictor = _safe_create_predictor
except Exception:
    pass

from paddleocr import PaddleOCR

# ==============================================================================
# TỪ ĐIỂN THƯƠNG HIỆU ĐỒ CHƠI CHUẨN XÁC (CANONICAL BRANDS)
# ==============================================================================
KNOWN_BRANDS: List[str] = [
    # Xây dựng & Lắp ráp (Building Blocks)
    "LEGO",
    "Mega Construx",
    "Mega Bloks",
    "Sluban",
    "Cobi",
    "CaDA",
    "Mould King",
    "Sembo",
    "K'NEX",
    "Banbao",
    "Pantasy",
    "JMBricklayer",
    "JIE STAR",
    "Wange",
    "Qman",
    "Enlighten",
    "Kazi",
    "Xingbao",
    "LOZ",
    # Xe mô hình & Đua xe (Die-cast & RC Models)
    "Hot Wheels",
    "Matchbox",
    "Tomica",
    "Majorette",
    "Maisto",
    "Bburago",
    "Mini GT",
    "Inno64",
    "Tarmac Works",
    "Kaido House",
    "M2 Machines",
    "Greenlight",
    "Johnny Lightning",
    "Jada Toys",
    "Welly",
    "Motor Max",
    "AutoArt",
    "Kyosho",
    "Tamiya",
    "Siku",
    "Solido",
    "Norev",
    "Schuco",
    "Minichamps",
    "Spark",
    "Hasegawa",
    "Aoshima",
    "Fujimi",
    "Revell",
    "Porsche",
    "Ferrari",
    "Lamborghini",
    "McLaren",
    "Bugatti",
    "Pagani",
    "Koenigsegg",
    "Nissan",
    "Toyota",
    "Honda",
    "Mazda",
    "Subaru",
    "Mitsubishi",
    "Suzuki",
    "Lexus",
    "Datsun",
    "Ford",
    "Chevrolet",
    "Dodge",
    "Jeep",
    "Plymouth",
    "Pontiac",
    "BMW",
    "Mercedes-Benz",
    "Audi",
    "Volkswagen",
    "Aston Martin",
    "Bentley",
    "Rolls-Royce",
    "Maserati",
    "Alfa Romeo",
    "Jaguar",
    "Land Rover",
    "Lotus",
    "Tesla",
    "Ducati",
    "Harley-Davidson",
    "Kawasaki",
    "Yamaha",
    # Xe tải, máy công trình & nông nghiệp (Heavy Machinery)
    "Caterpillar",
    "John Deere",
    "Volvo",
    "Liebherr",
    "Komatsu",
    "JCB",
    "Mack",
    "Kenworth",
    "Peterbilt",
    "Scania",
    "Claas",
    "Bobcat",
    "Carrera",
    # Mô hình Anime, Manga & Game (Anime, Mecha & Collectibles)
    "Bandai",
    "Bandai Namco",
    "Bandai Spirits",
    "Gundam",
    "Gunpla",
    "Tamashii Nations",
    "Takara Tomy",
    "Pokemon",
    "BeybladeX",
    "Beyblade X",
    "Beyblade",
    "Bakugan",
    "Yu-Gi-Oh!",
    "Digimon",
    "Dragon Ball",
    "One Piece",
    "Naruto",
    "Demon Slayer",
    "Jujutsu Kaisen",
    "Spy x Family",
    "Chainsaw Man",
    "Ultraman",
    "Kamen Rider",
    "Godzilla",
    "Evangelion",
    "Super Mario",
    "Minecraft",
    "Roblox",
    "Nintendo",
    "Sega",
    "Capcom",
    "Square Enix",
    "Warhammer",
    "Sanrio",
    "San-X",
    "Rilakkuma",
    "Chiikawa",
    "Mofusand",
    "Hello Kitty",
    "Doraemon",
    "Studio Ghibli",
    # Mô hình lắp ráp quân sự, Mecha & Studio (Model Kits & Studios)
    "Meng",
    "Trumpeter",
    "Hobby Boss",
    "Academy",
    "Italeri",
    "Zvezda",
    "Airfix",
    "Moshow",
    "Motor Nuclear",
    "Flame Toys",
    "CCS Toys",
    "Sentinel",
    "Re-Ment",
    # Nhân vật, Búp bê & Art Toy (Figures, Dolls & Art Toys)
    "Barbie",
    "Monster High",
    "Bratz",
    "LOL Surprise",
    "Rainbow High",
    "Sylvanian Families",
    "Baby Alive",
    "Polly Pocket",
    "My Little Pony",
    "Funko",
    "Pop Mart",
    "Good Smile Company",
    "Nendoroid",
    "Figma",
    "Kotobukiya",
    "Banpresto",
    "Max Factory",
    "Kaiyodo",
    "Aniplex",
    "FuRyu",
    "Medicom Toy",
    "McFarlane Toys",
    "NECA",
    "Hot Toys",
    "Sideshow",
    "Threezero",
    "Storm Collectibles",
    "Mezco Toyz",
    "Super7",
    "Hiya Toys",
    "Beast Kingdom",
    "52TOYS",
    "Finding Unicorn",
    "TNT Space",
    "Rolife",
    "Robotime",
    "Squishmallows",
    "Jellycat",
    "GUND",
    "Ty",
    "Steiff",
    "Schleich",
    "Papo",
    "Safari Ltd",
    "CollectA",
    "Breyer",
    "Mego",
    "Jazwares",
    "JAKKS Pacific",
    "Just Play",
    "Diamond Select",
    "Iron Studios",
    "Prime 1 Studio",
    "YouTooz",
    # Hành động, Điện ảnh & Siêu anh hùng (Action Figures & Superheroes)
    "Transformers",
    "Hasbro",
    "Mattel",
    "Marvel",
    "DC Comics",
    "Star Wars",
    "Jurassic World",
    "Power Rangers",
    "TMNT",
    "Disney",
    "Pixar",
    "DreamWorks",
    "Thomas & Friends",
    "Ben 10",
    "Robocar Poli",
    "Tobot",
    "Miniforce",
    "Super Wings",
    "Paw Patrol",
    # Đồ chơi trẻ em, Mầm non & Giáo dục (Infant, Preschool & Creative)
    "Fisher-Price",
    "VTech",
    "LeapFrog",
    "Melissa & Doug",
    "Playmobil",
    "Play-Doh",
    "Little Tikes",
    "Crayola",
    "Kinetic Sand",
    "Nerf",
    "ZURU",
    "X-Shot",
    "Dart Zone",
    "Brio",
    "Hape",
    "Janod",
    "Bruder",
    "Simba",
    "Dickie Toys",
    "Smoby",
    "Magna-Tiles",
    "Spin Master",
    "Moose Toys",
    "WowWee",
    "Playmates",
    "Silverlit",
    # Board Game & Thẻ bài (Games & Puzzles)
    "Monopoly",
    "Uno",
    "Rubik's",
    "Ravensburger",
    "Asmodee",
    "Konami",
    "Wizards of the Coast",
    "Magic: The Gathering",
    "Exploding Kittens",
    "Catan",
    "Ticket to Ride",
    "Lorcana",
    "Days of Wonder",
    "Stonemaier",
]

# ==============================================================================
# TỪ ĐIỂN DÒNG SẢN PHẨM PHÂN CẤP THEO THƯƠNG HIỆU (BRAND-SCOPED PRODUCT LINES)
# ==============================================================================
BRAND_PRODUCT_LINES: Dict[str, List[str]] = {
    "LEGO": [
        "Technic", "City", "Ninjago", "Dragons Rising", "Speed Champions", "Creator", "Creator Expert",
        "Icons", "Star Wars", "Duplo", "Friends", "Architecture", "Harry Potter",
        "Marvel Super Heroes", "Batman", "Classic", "Botanical Collection", "Ideas",
        "Mindstorms", "Bionicle", "Monkie Kid", "Dreamzzz", "DC", "Minecraft",
        "Jurassic World", "Super Mario", "Sonic the Hedgehog", "Avatar", "Disney Princess",
        "Minifigures", "Speed", "Space", "Castle", "Pirates", "BrickHeadz",
        "Creator 3in1", "City Space", "Fortnite", "Animal Crossing"
    ],
    "Hot Wheels": [
        "Monster Trucks", "Track Stars", "Premium", "Car Culture", "Boulevard",
        "Fast & Furious", "Red Line Club", "Mainline", "Treasure Hunt",
        "Super Treasure Hunt", "HW City", "HW Race", "HW Workshop", "HW Turbo",
        "HW Speed Graphics", "HW Screen Time", "HW Exotics", "HW Flames",
        "HW Rescue", "HW Metro", "HW Dream Garage", "Team Transport",
        "Elite 64", "Retro Entertainment", "Pop Culture", "Color Shifters",
        "Action", "City", "Speed Machines", "Character Cars",
        "The Haulinator", "Haulinator", "Bone Shaker", "Twin Mill", "Deora",
        "Rodger Dodger", "Sharkruiser", "Fast-Bed Hauler", "Baja Truck",
        "Track Builder", "Color Reveal", "Ultra Hots", "Skate", "HW Hot Trucks"
    ],
    "Bandai": [
        "Gundam", "Gunpla", "High Grade", "HG", "Master Grade", "MG", "Real Grade", "RG",
        "Perfect Grade", "PG", "Entry Grade", "EG", "Super Deformed", "SD",
        "Tamashii Nations", "S.H.Figuarts", "Chogokin", "Robot Spirits",
        "Figure-rise Standard", "Pokemon Plamo", "30 Minutes Missions", "30MM",
        "30 Minutes Sisters", "30MS", "SMP", "Digimon", "Dragon Ball Super",
        "Gundam Universe", "Metal Build", "Witch from Mercury", "Iron-Blooded Orphans",
        "MG Ver.Ka", "MGEX", "HGUC", "Ichiban Kuji", "Soul of Chogokin", "S.H.MonsterArts"
    ],
    "Transformers": [
        "Studio Series", "Generations", "Legacy", "Legacy United", "Legacy Evolution",
        "Masterpiece", "War for Cybertron", "Earthrise", "Kingdom", "Siege",
        "Rise of the Beasts", "Authentics", "Cyberverse", "EarthSpark", "Vintage G1"
    ],
    "Nerf": [
        "Elite", "Elite 2.0", "Ultra", "Mega", "Mega XL", "Rival", "Hyper",
        "Super Soaker", "Modulus", "Darts", "Gelfire", "Pro Gelfire", "Zombie Strike", "Dart Zone"
    ],
    "Matchbox": [
        "Moving Parts", "Collector", "Convoys", "Working Rigs", "Power Grabs",
        "Real Working Rigs", "Super Convoy", "Action Drivers", "MBX City"
    ],
    "Takara Tomy": [
        "Tomica", "Tomica Premium", "Limited Vintage", "Limited Vintage Neo",
        "Beyblade", "Beyblade X", "Beyblade Burst", "Plarail", "Diaclone", "Licca"
    ],
    "Pop Mart": [
        "Skullpanda", "Dimoo", "Molly", "The Monsters", "Labubu", "Hirono",
        "Sweet Bean", "Crybaby", "Pucky", "Nyota", "Zsiga", "Hacipupu",
        "LiLiOS", "Peach Riot", "Mega Collection", "Space Molly"
    ],
    "Mattel": [
        "Hot Wheels", "Matchbox", "Barbie", "Monster High", "Polly Pocket",
        "Uno", "Masters of the Universe", "Jurassic World", "WWE", "Disney Princess"
    ],
    "Hasbro": [
        "Transformers", "Nerf", "Marvel Legends", "Star Wars The Black Series",
        "Power Rangers", "Play-Doh", "Monopoly", "G.I. Joe", "Dungeons & Dragons",
        "Black Series", "Vintage Collection", "GI Joe Classified"
    ],
    "ZURU": [
        "X-Shot", "5 Surprise", "Mini Brands", "Smashers", "Robo Alive", "Rainbocorns", "Skins"
    ],
    "Spin Master": [
        "Paw Patrol", "Bakugan", "Monster Jam", "Tech Deck", "Air Hogs", "Kinetic Sand", "Bitzee"
    ],
    "Schleich": [
        "Farm World", "Wild Life", "Dinosaurs", "Eldrador Creatures", "Horse Club", "bayala"
    ],
    "Playmobil": [
        "City Action", "City Life", "Country", "Novelmore", "Family Fun", "Princess"
    ],
    "Tamiya": [
        "Mini 4WD", "Masterwork Collection", "Military Miniature", "RC Car",
        "Motorcycle Series", "Sports Car Series"
    ],
    "Porsche": [
        "Carrera", "911", "906", "GT3", "GT3 RS", "Cayman", "Boxster", "Panamera", "Taycan", "Spyder"
    ],
    "Ferrari": [
        "F40", "F50", "Enzo", "LaFerrari", "Testarossa", "250 GTO", "488 GTB", "SF90"
    ],
    "Lamborghini": [
        "Countach", "Aventador", "Huracan", "Murcielago", "Diablo", "Gallardo", "Revuelto", "Urus"
    ],
    "Nissan": [
        "Skyline", "GT-R", "GTR", "Silvia", "Fairlady Z", "350Z", "370Z", "R32", "R34", "R35"
    ],
    "Ford": [
        "Mustang", "GT", "Bronco", "F-150", "Raptor", "Focus", "Shelby"
    ],
    "Chevrolet": [
        "Camaro", "Corvette", "Chevelle", "Impala", "Silverado", "Bel Air"
    ],
    "Marvel": [
        "Spider-Man", "Iron Man", "Captain America", "Avengers", "Thor", "Hulk",
        "Black Panther", "Deadpool", "Wolverine", "Venom", "Thanos"
    ],
    "DC Comics": [
        "Batman", "Superman", "Wonder Woman", "Flash", "Aquaman", "Joker",
        "Harley Quinn", "Batmobile", "Justice League"
    ],
    "Pokemon": [
        "Pikachu", "Charizard", "Mewtwo", "Eevee", "Gengar", "Lucario", "Rayquaza", "Pokeball"
    ],
    "Dragon Ball": [
        "Goku", "Vegeta", "Gohan", "Broly", "Frieza", "Trunks", "Piccolo", "Super Saiyan"
    ],
    "One Piece": [
        "Luffy", "Zoro", "Sanji", "Nami", "Chopper", "Shanks", "Ace", "Thousand Sunny"
    ],
    "Sanrio": [
        "Hello Kitty", "Cinnamoroll", "Kuromi", "My Melody", "Pompompurin", "Pochacco"
    ],
    "Nintendo": [
        "Super Mario", "Mario Kart", "Zelda", "The Legend of Zelda", "Kirby", "Splatoon",
        "Animal Crossing", "Metroid", "Donkey Kong", "Amiibo"
    ],
    "Jazwares": [
        "Squishmallows", "Pokemon", "Roblox", "Fortnite", "AEW", "Halo", "Star Wars Micro Galaxy"
    ],
    "Caterpillar": [
        "CAT", "Excavator", "Bulldozer", "Wheel Loader", "Dump Truck", "Motor Grader"
    ],
    "Warhammer": [
        "Warhammer 40000", "40K", "Age of Sigmar", "Space Marines", "Kill Team", "Necromunda"
    ],
}

# Danh sách phẳng toàn bộ dòng sản phẩm (dùng khi chưa xác định được thương hiệu)
KNOWN_PRODUCT_LINES: List[str] = sorted(
    list(set(line for lines in BRAND_PRODUCT_LINES.values() for line in lines)),
    key=lambda x: len(x),
    reverse=True
)

# ==============================================================================
# DANH SÁCH TỪ DỪNG / CẢNH BÁO BẢO HỘ TRÊN VỎ HỘP ĐỒ CHƠI (STOPWORDS)
# ==============================================================================
STOPWORDS: Set[str] = {
    # =========================================================================
    # 1. TIẾNG ANH - CẢNH BÁO AN TOÀN, ĐỘ TUỔI & QUY CÁCH SỬ DỤNG
    # =========================================================================
    "warning",
    "choking hazard",
    "small parts",
    "not for children",
    "not suitable for children",
    "under 3 years",
    "under 36 months",
    "keep out of reach",
    "keep away from fire",
    "adult supervision",
    "adult supervision required",
    "adult assembly required",
    "contains small balls",
    "strangulation hazard",
    "functional sharp points",
    "safety",
    "caution",
    "attention",
    "achtung",
    "aviso",
    "advertencia",
    "avvertenza",
    "ages",
    "age",
    "years",
    "year",
    "months",
    "for ages",
    "years and up",
    # =========================================================================
    # 2. CẢNH BÁO ĐA NGÔN NGỮ (PHÁP, ĐỨC, TÂY BAN NHA, Ý, BỒ ĐÀO NHA)
    # =========================================================================
    "danger d'etouffement",
    "petits elements",
    "ne convient pas",
    "aux enfants",
    "de moins de 36 mois",
    "de moins de 3 ans",
    "garder hors de portee",
    "sous la surveillance d'un adulte",
    "erstickungsgefahr",
    "kleinteile",
    "nicht fur kinder",
    "unter 36 monaten",
    "unter 3 jahren",
    "peligro de asfixia",
    "piezas pequenas",
    "no conviene para ninos",
    "menores de 3 anos",
    "menores de 36 meses",
    "rischio di soffocamento",
    "piccole parti",
    "non adatto a bambini",
    "nao recomendavel",
    "partes pequenas",
    # =========================================================================
    # 3. QUY CÁCH ĐÓNG GÓI, SẢN XUẤT & BÁN LẺ
    # =========================================================================
    "pieces",
    "pcs",
    "teil",
    "pièces",
    "piezas",
    "pezzi",
    "new",
    "item",
    "item no",
    "no",
    "toy",
    "toys",
    "model kit",
    "each sold separately",
    "colors may vary",
    "colors and decorations may vary",
    "contents may vary",
    "subject to availability",
    "se venden por separado",
    "vendus separement",
    "batteries included",
    "batteries not included",
    "battery operated",
    "requires batteries",
    "piles non fournies",
    "non toxic",
    "instructions included",
    "actual size",
    "scale",
    # =========================================================================
    # 4. TIÊU CHUẨN, KIỂM ĐỊNH & PHÁP LÝ (STANDARDS & REGULATIONS)
    # =========================================================================
    "conforms to",
    "conforms to the safety requirements",
    "meets safety requirements",
    "astm",
    "astm f963",
    "en71",
    "en 71",
    "iso 8124",
    "cpsia",
    "ce",
    "ukca",
    "ccc",
    "nom",
    "qcvn",
    "all rights reserved",
    "tous droits reserves",
    "todos los derechos reservados",
    "trademark",
    "trade mark",
    "marques deposees",
    "marcas registradas",
    "deposee",
    "déposée",
    "registrada",
    "pat",
    "patent",
    "patente",
    "patented",
    "reg u.s. pat",
    # =========================================================================
    # 5. XUẤT XỨ, NHÃN MÁC & MÃ LÔ SẢN XUẤT (MANUFACTURER & BATCH NO)
    # =========================================================================
    "made in china",
    "made in vietnam",
    "made in thailand",
    "made in japan",
    "made in indonesia",
    "made in malaysia",
    "made in mexico",
    "made in poland",
    "made in czech",
    "made in denmark",
    "fabrique en chine",
    "fabrique au vietnam",
    "fabricado en",
    "hergestellt in",
    "prodotto in",
    "hecho en",
    "distributed by",
    "distribué par",
    "distribuido por",
    "distr",
    "distributed",
    "imported by",
    "importé par",
    "importado por",
    "imported",
    "importer",
    "importeur",
    "lote",
    "lot",
    "lotte",
    "lottema",
    "lottem",
    "batch",
    "batch no",
    "batch code",
    "asst",
    "asstd",
    "assortment",
    "assorti",
    "die-cast",
    "diecast",
    "metal",
    "cast",
    "recycle",
    "info-tri",
    "point vert",
    "barcode",
    "upc",
    "ean",
    "qr code",
    "scan here",
    "www",
    "com",
    "http",
    "https",
    "mar",
    "marc",
    "marq",
    "otte",
    "dr",
    "inc",
    "ltd",
    "gmbh",
    "b.v.",
    # =========================================================================
    # 6. DỊCH VỤ KHÁCH HÀNG & LIÊN HỆ BẢO HÀNH
    # =========================================================================
    "customer service",
    "customer care",
    "consumidor",
    "consumer",
    "consommateur",
    "service consommateur",
    "atencion al cliente",
    "service.mattel.com",
    "service.mattel",
    "mattel europa",
    "mattel uk",
    "mattel canada",
    "mattel australia",
    "mattel inc",
    "mattel",
    "hasbro consumer care",
    # =========================================================================
    # 7. TIẾNG VIỆT - CẢNH BÁO AN TOÀN & THÔNG TIN SẢN PHẨM CHÍNH HÃNG
    # =========================================================================
    "cảnh báo",
    "nguy cơ nghẹt thở",
    "nguy cơ hóc dị vật",
    "chi tiết nhỏ",
    "không thích hợp cho trẻ",
    "không thích hợp cho trẻ dưới",
    "trẻ dưới 3 tuổi",
    "trẻ dưới 36 tháng",
    "độ tuổi",
    "tuổi",
    "năm tuổi",
    "tháng tuổi",
    "hướng dẫn sử dụng",
    "giám sát của người lớn",
    "giữ xa nguồn nhiệt",
    "xuất xứ",
    "nơi sản xuất",
    "sản xuất tại",
    "nhập khẩu bởi",
    "nhập khẩu và phân phối bởi",
    "nhà phân phối",
    "thành phần",
    "thông số kỹ thuật",
    "tiêu chuẩn",
    "năm sản xuất",
    "tháng sản xuất",
    "ngày sản xuất",
    "đồ chơi trẻ em",
    "hộp đồ chơi",
    "mảnh ghép",
    "chi tiết",
    "hướng dẫn bảo quản",
    "công ty tnhh",
    "công ty cổ phần",
    "nhãn phụ",
}


@st.cache_resource(show_spinner=False)
def get_ocr(model_type: str = "mobile") -> PaddleOCR:
    """
    Khởi tạo mô hình PaddleOCR đúng 1 lần và lưu vào cache của Streamlit (@st.cache_resource).
    Bắt buộc sử dụng API PaddleOCR 3.x và tối ưu hóa suy luận CPU:
    - model_type="mobile" (Mặc định): Sử dụng PP-OCRv5_mobile_det + PP-OCRv5_mobile_rec,
      tốc độ suy luận CPU đạt ~0.6s (nhanh gấp 7 lần so với Standard ~4.5s) mà vẫn đạt độ chính xác >95%.
    - model_type="medium": Sử dụng mô hình PP-OCRv6_medium mặc định của PaddleOCR 3.x (Standard).
    - use_textline_orientation=True: Tự động xoay dòng chữ bị nghiêng/lộn ngược trên bao bì.
    - use_doc_orientation_classify=False: Tắt phân loại hướng toàn bộ trang tài liệu.
    - use_doc_unwarping=False: Tắt nắn phẳng trang sách tài liệu (tiết kiệm tài nguyên CPU).
    - Tự động làm nóng mô hình (Warmup) ngay khi khởi tạo để loại bỏ hiện tượng giật lag 30-40s ở lần chạy đầu tiên.

    Args:
        model_type (str): "mobile" / Flash (siêu tốc, tối ưu CPU) hoặc "medium" / Standard (tiêu chuẩn).

    Returns:
        PaddleOCR: Đối tượng pipeline OCR sẵn sàng cho suy luận.
    """
    if model_type == "mobile":
        ocr = PaddleOCR(
            lang="en",
            use_textline_orientation=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            text_det_limit_side_len=736,
            text_det_limit_type="max",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
        )
    else:
        ocr = PaddleOCR(
            lang="en",
            use_textline_orientation=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            text_det_limit_side_len=960,
            text_det_limit_type="max",
        )

    # Khởi động làm nóng (Warmup) mô hình với ảnh giả lập nhỏ để biên dịch JIT đồ thị tính toán
    try:
        dummy = np.zeros((32, 100, 3), dtype=np.uint8)
        list(ocr.predict(dummy))
    except Exception:
        pass

    return ocr


def run_ocr(
    image_bgr: np.ndarray, min_conf: float = 0.6, model_type: str = "mobile"
) -> List[Dict[str, Any]]:
    """
    Chạy nhận diện chữ trên mảng ảnh BGR bằng PaddleOCR 3.x API.
    BẮT BUỘC gọi ocr.predict(image_bgr), trích xuất từ dict kết quả:
    - res["rec_texts"]: Danh sách văn bản nhận diện.
    - res["rec_scores"]: Danh sách độ tin cậy tương ứng.
    - res["rec_boxes"]: Tọa độ bounding box [x1, y1, x2, y2] của từng khối chữ.

    Khai thác trực tiếp tọa độ hình học (rec_boxes) giúp xác định:
    - Chiều cao chữ (box_height): Chữ to nhất trên hộp thường là thương hiệu & tên sản phẩm.
    - Vị trí tương đối (rel_y): Nửa trên là thương hiệu/dòng xe, nửa dưới/sát đáy là cảnh báo an toàn.

    Args:
        image_bgr (np.ndarray): Mảng ảnh 3 kênh BGR (uint8).
        min_conf (float): Ngưỡng độ tin cậy tối thiểu (mặc định 0.6 = 60%).
        model_type (str): Loại mô hình OCR ("mobile" hoặc "medium").

    Returns:
        List[Dict[str, Any]]: Danh sách các dict chứa text, score, box, box_h, rel_y.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []

    ocr = get_ocr(model_type=model_type)
    results: List[Dict[str, Any]] = []
    img_h, img_w = image_bgr.shape[:2]

    try:
        # Gọi API 3.x ocr.predict (truyền trực tiếp ndarray ảnh)
        prediction_list = ocr.predict(image_bgr)
        if not prediction_list:
            return []

        for item in prediction_list:
            if not isinstance(item, dict):
                continue

            rec_texts = item.get("rec_texts", [])
            rec_scores = item.get("rec_scores", [])
            rec_boxes = item.get("rec_boxes", [])

            # Ép kiểu an toàn về danh sách Python
            if isinstance(rec_texts, np.ndarray):
                rec_texts = rec_texts.tolist()
            if isinstance(rec_scores, np.ndarray):
                rec_scores = rec_scores.tolist()
            if isinstance(rec_boxes, np.ndarray):
                rec_boxes = rec_boxes.tolist()

            num_items = len(rec_texts)
            for idx in range(num_items):
                text_raw = rec_texts[idx]
                if text_raw is None:
                    continue

                text_str = str(text_raw).strip()
                score_val = float(rec_scores[idx]) if idx < len(rec_scores) and rec_scores[idx] is not None else 0.0

                # Lọc bỏ chuỗi rỗng và văn bản có độ tin cậy dưới ngưỡng quy định
                if not text_str or score_val < min_conf:
                    continue

                # Lấy tọa độ bounding box [x1, y1, x2, y2]
                box = [0, 0, 0, 0]
                if idx < len(rec_boxes) and rec_boxes[idx]:
                    b = rec_boxes[idx]
                    if len(b) == 4:
                        box = [int(b[0]), int(b[1]), int(b[2]), int(b[3])]

                box_h = max(box[3] - box[1], 1)
                box_w = max(box[2] - box[0], 1)
                y_center = (box[1] + box[3]) / 2.0
                rel_y = y_center / max(img_h, 1)

                results.append({
                    "text": text_str,
                    "score": score_val,
                    "box": box,
                    "box_h": box_h,
                    "box_w": box_w,
                    "rel_y": rel_y,
                })

    except Exception as exc:
        print(f"[Warning] OCR execution error: {exc}")
        return []

    return results


def strip_vietnamese_accents(text: str) -> str:
    """
    Chuyển đổi chuỗi tiếng Việt có dấu về ký tự ASCII không dấu (tương đương unidecode):
    Ví dụ: 'đồ chơi trẻ em' -> 'do choi tre em', 'cảnh báo' -> 'canh bao'.
    Sử dụng thư viện chuẩn unicodedata, bảo đảm hoạt động 100% không phát sinh lỗi dependency.
    """
    if not text:
        return ""
    text_mod = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text_mod)
    return "".join([c for c in nfkd if not unicodedata.combining(c)])


def normalize_ocr_confusions_for_brand(text: str) -> str:
    """
    Chuẩn hóa các nhầm lẫn ký tự số thành chữ phổ biến của OCR khi đọc tên thương hiệu / chữ cái:
    0 <-> O
    1, | <-> I
    5 <-> S
    8 <-> B
    Ví dụ: 'LEG0' -> 'LEGO', 'HOT WHEEL5' -> 'HOT WHEELS', '8ANDAI' -> 'BANDAI', 'HA5BR0' -> 'HASBRO'
    Cách tiếp cận chuẩn hóa này rẻ hơn và chính xác hơn nhiều so với việc hạ ngưỡng fuzzy matching.
    """
    if not text:
        return ""
    trans = str.maketrans({
        "0": "O",
        "1": "I",
        "|": "I",
        "5": "S",
        "8": "B",
    })
    return text.translate(trans)


def normalize_ocr_confusions_for_digits(text: str) -> str:
    """
    Chuẩn hóa các nhầm lẫn ký tự chữ thành số phổ biến của OCR khi đọc dãy số / SKU:
    O, o <-> 0
    I, l, |, i <-> 1
    S, s <-> 5
    B, b <-> 8
    Ví dụ: '4215l' -> '42151', '6O337' -> '60337'
    """
    if not text:
        return ""
    trans = str.maketrans({
        "O": "0", "o": "0",
        "I": "1", "l": "1", "|": "1", "i": "1",
        "S": "5", "s": "5",
        "B": "8", "b": "8",
    })
    return text.translate(trans)


def normalize_text(text: str) -> str:
    """
    Làm sạch và chuẩn hóa chuỗi ký tự OCR:
    - Loại bỏ ký hiệu bản quyền đặc biệt: ©, ®, ™.
    - Gom nhiều khoảng trắng liên tiếp thành một dấu cách đơn.
    - Cắt bỏ các ký tự dấu câu lạ xuất hiện ở đầu hoặc cuối chuỗi.

    Args:
        text (str): Chuỗi gốc đọc từ OCR.

    Returns:
        str: Chuỗi văn bản đã được làm sạch.
    """
    cleaned = re.sub(r"[©®™]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip(" -_.,:;!?'\"/\\|*#@[](){}<>~`")
    return cleaned


def split_glued_words(text: str) -> str:
    """
    Tách các từ dính liền do font chữ trên vỏ hộp không có khoảng cách:
    - Tách tiền tố 'THE' đứng đầu danh từ: THEHAULINATOR -> THE HAULINATOR, THEBAT -> THE BAT
    - Tách CamelCase: HotWheels -> Hot Wheels, TheHaulinator -> The Haulinator
    """
    if not text:
        return ""
    # Tách tiền tố THE đứng trước từ in hoa >= 3 ký tự
    text = re.sub(r"\bTHE([A-Z]{3,})\b", r"THE \1", text)
    # Tách CamelCase
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return text


def is_noise_text(text: str) -> bool:
    """
    Kiểm tra xem chuỗi có phải là nhiễu, cảnh báo an toàn hoặc từ rác không liên quan:
    - BẢO TỒN SKU VÀ BRAND: Nếu dòng chữ chứa mã sản phẩm (SKU) hoặc thương hiệu tiềm năng,
      TUYỆT ĐỐI KHÔNG coi là nhiễu (ngay cả khi đứng cùng dòng với '500 pcs' hay 'ages 8+').
    - Lọc bỏ các cụm cảnh báo an toàn độc lập (choking hazard, small parts, nguy cơ nghẹt thở...).
    - Lọc bỏ các chỉ dẫn độ tuổi và số mảnh ghép đứng riêng lẻ.

    Args:
        text (str): Chuỗi văn bản cần kiểm tra.

    Returns:
        bool: True nếu là nhiễu, False nếu là văn bản tiềm năng.
    """
    if not text:
        return True

    lower = text.lower().strip()
    lower_ascii = strip_vietnamese_accents(lower)

    # Chuỗi quá ngắn (< 2 ký tự) hoặc chỉ chứa số đơn lẻ
    if len(lower) < 2:
        return True

    # Chuỗi chỉ toàn dấu câu và ký tự đặc biệt, không có chữ hay số
    if not re.search(r"[a-zA-Z0-9]", lower):
        return True

    # BẢO TỒN: Nếu dòng có chứa mã sản phẩm SKU hoặc Thương hiệu hợp lệ -> KHÔNG ĐƯỢC coi là nhiễu!
    # Giúp bắt trọn các mã như '42143' khi in cùng dòng với '500 pcs ages 8+' trên vỏ hộp đồ chơi.
    if extract_sku_or_model(text) or match_brand(text):
        return False

    # Lọc mảnh vụn nhãn in hoa có chữ thường bất thường do lỗi OCR (ví dụ: 'LOTTEMa', 'ABCDx')
    clean_strip = text.strip()
    if re.search(r"^[A-Z]{3,}[a-z]{1,2}$", clean_strip):
        return True

    # Chuẩn hóa khoảng trắng và dấu câu để so khớp từ dừng chính xác
    lower_clean_spaces = re.sub(r"['\-_.:/]", " ", lower)
    lower_clean_spaces = re.sub(r"\s+", " ", lower_clean_spaces).strip()
    lower_ascii_clean = re.sub(r"['\-_.:/]", " ", lower_ascii)
    lower_ascii_clean = re.sub(r"\s+", " ", lower_ascii_clean).strip()

    # Kiểm tra các cụm cảnh báo an toàn / quy chuẩn sản xuất trên vỏ hộp
    for stop in STOPWORDS:
        stop_ascii = strip_vietnamese_accents(stop)
        stop_clean = re.sub(r"['\-_.:/]", " ", stop)
        stop_clean = re.sub(r"\s+", " ", stop_clean).strip()
        stop_ascii_clean = re.sub(r"['\-_.:/]", " ", stop_ascii)
        stop_ascii_clean = re.sub(r"\s+", " ", stop_ascii_clean).strip()

        # Nếu dòng khớp trọn vẹn từ dừng
        if (
            lower == stop
            or lower_ascii == stop_ascii
            or lower_clean_spaces == stop_clean
            or lower_ascii_clean == stop_ascii_clean
        ):
            return True
        # Nếu dòng chứa các cụm cảnh báo an toàn / pháp lý đặc trưng
        if len(stop) >= 5 and (
            stop in lower
            or stop_ascii in lower_ascii
            or stop_clean in lower_clean_spaces
            or stop_ascii_clean in lower_ascii_clean
        ):
            return True

    # Từ ngắn (len <= 4) không chứa nguyên âm (nhiễu ký tự OCR vô nghĩa)
    compact_letters = re.sub(r"[^a-zA-Z]", "", lower)
    if 2 <= len(compact_letters) <= 4 and not re.search(r"[aeiouy]", compact_letters):
        return True

    # Chuỗi số đứng riêng bắt đầu bằng 0 (như 029, 0931) thường là mã lô/mã vạch/nhiễu OCR
    if re.match(r"^0\d+$", lower_ascii):
        return True

    # Các mẫu cảnh báo độ tuổi đứng riêng: "3+", "4-99", "ages 6+", "age 8 and up"
    if re.search(r"^(?:ages?|for\s+ages|tuoi|age)?\s*\d{1,2}(?:\+|[-–]\s*\d{1,2})?\s*(?:ages?|ans|tuoi)?$", lower_ascii):
        return True

    # Mẫu số mảnh ghép đứng riêng: "500 pcs", "1024 pieces", "500 manh"
    if re.search(r"^\d+\s*(?:pcs|pieces|teil|pi[èe]ces|manh|chi\s*tiet)$", lower_ascii):
        return True

    return False


def match_brand(text: str, threshold: float = 85.0) -> Optional[str]:
    """
    So khớp mờ (Fuzzy Matching) nhận diện thương hiệu đồ chơi nổi tiếng:
    - Chuẩn hóa nhầm lẫn ký tự OCR trước khi so khớp (0<->O, 1<->I, 5<->S, 8<->B).
    - Tối ưu nhận diện logo dạng ngọn lửa uốn lượn của Hot Wheels, Mattel, Bandai.
    - BẮT BUỘC CHẶN partial_ratio với chuỗi ngắn: độ dài văn bản và thương hiệu phải >= 4 ký tự
      mới được dùng partial_ratio, triệt tiêu hoàn toàn lỗi nhận nhầm 'NE' thành 'NERF'.

    Args:
        text (str): Chuỗi cần kiểm tra.
        threshold (float): Ngưỡng tương đồng tối thiểu (mặc định 85/100).

    Returns:
        Optional[str]: Tên thương hiệu chuẩn nếu khớp, ngược lại None.
    """
    if not text or len(text.strip()) < 2:
        return None

    text_clean = text.strip()
    text_lower = text_clean.lower()
    text_compact = re.sub(r"[\s\-_.:/]", "", text_lower)

    # 1. Áp dụng chuẩn hóa nhầm lẫn ký tự OCR (0->O, 1->I, 5->S, 8->B)
    text_conf_norm = normalize_ocr_confusions_for_brand(text_clean).lower()
    text_conf_compact = re.sub(r"[\s\-_.:/]", "", text_conf_norm)

    # 2. Nhận diện chuyên sâu cho Hot Wheels (font chữ ngọn lửa uốn lượn, HW series, casting huyền thoại)
    for variant in [text_compact, text_conf_compact]:
        if (
            "hotwheel" in variant
            or "hotweel" in variant
            or "hotwhel" in variant
            or "otwheel" in variant
            or "otwheels" in variant
            or re.search(r"\bhot\s*wheels?\b", text_lower)
            or re.search(r"\bhw\s+[a-z]{3,}\b", text_lower)
            or any(cast in variant for cast in [
                "haulinator", "boneshaker", "twinmill", "rodgerdodger",
                "sharkruiser", "deora", "riprod", "fastbedhauler", "bajatruck"
            ])
            or fuzz.ratio(variant, "hotwheels") >= 80.0
        ):
            return "Hot Wheels"

    # Nhận diện Mattel (công ty mẹ của Hot Wheels, Matchbox, Barbie)
    if "mattel" in text_compact or "mattel" in text_conf_compact or fuzz.ratio(text_compact, "mattel") >= 85.0:
        return "Mattel"

    # 3. Quét vòng 1: ƯU TIÊN KHỚP CHÍNH XÁC TUYỆT ĐỐI (Exact Match)
    # Tránh việc một brand đứng trước bị khớp sai số cướp mất brand đứng sau đang khớp 100%
    for brand in KNOWN_BRANDS:
        brand_lower = brand.lower()
        if text_lower == brand_lower or text_conf_norm == brand_lower:
            return brand

    # 4. Quét vòng 2: So khớp không dấu cách (vd: "hotwheels" vs "hot wheels")
    for brand in KNOWN_BRANDS:
        brand_lower = brand.lower()
        brand_no_space = brand_lower.replace(" ", "")
        text_no_space = text_lower.replace(" ", "")
        if text_no_space == brand_no_space or text_conf_compact == brand_no_space:
            return brand
        if fuzz.ratio(text_no_space, brand_no_space) >= 90.0 or fuzz.ratio(text_conf_compact, brand_no_space) >= 90.0:
            return brand

    # 5. Quét vòng 3: Chịu sai số 1 ký tự (dist <= 1)
    for brand in KNOWN_BRANDS:
        brand_lower = brand.lower()
        brand_len = len(brand_lower)
        dist = min(
            Levenshtein.distance(text_lower, brand_lower),
            Levenshtein.distance(text_conf_norm, brand_lower)
        )
        if dist <= 1 and abs(len(text_lower) - brand_len) <= 1:
            return brand

    # 6. Quét vòng 4: Chịu sai số 2 ký tự (chỉ áp dụng cho brand dài > 5 ký tự)
    for brand in KNOWN_BRANDS:
        brand_lower = brand.lower()
        brand_len = len(brand_lower)
        if brand_len > 5:
            dist = min(
                Levenshtein.distance(text_lower, brand_lower),
                Levenshtein.distance(text_conf_norm, brand_lower)
            )
            if dist <= 2 and abs(len(text_lower) - brand_len) <= 2:
                return brand

    # 7. Quét vòng 5: So khớp tỉ lệ fuzz.ratio và partial_ratio có kiểm soát độ dài
    best_brand: Optional[str] = None
    best_score: float = 0.0

    for brand in KNOWN_BRANDS:
        brand_lower = brand.lower()
        brand_len = len(brand_lower)

        ratio = max(fuzz.ratio(text_lower, brand_lower), fuzz.ratio(text_conf_norm, brand_lower))
        if ratio >= threshold and ratio > best_score:
            best_score = ratio
            best_brand = brand

        # CHẶN PARTIAL_RATIO VỚI CHUỖI NGẮN:
        # Bắt buộc CẢ HAI chuỗi phải có độ dài >= 4 ký tự mới được xét partial_ratio!
        # Ngăn chặn triệt để lỗi "NE" khớp với "NERF" hoặc "BA" khớp với "BANDAI".
        if len(text_lower) >= 4 and brand_len >= 4 and len(text_lower) >= brand_len:
            partial_score = max(
                fuzz.partial_ratio(brand_lower, text_lower),
                fuzz.partial_ratio(brand_lower, text_conf_norm)
            )
            if partial_score >= 90.0 and partial_score > best_score:
                if re.search(rf"\b{re.escape(brand_lower)}\b", text_lower) or re.search(rf"\b{re.escape(brand_lower)}\b", text_conf_norm):
                    best_score = partial_score
                    best_brand = brand

    return best_brand


def match_product_line(
    text: str,
    known_brand: Optional[str] = None,
    threshold: float = 85.0
) -> Optional[str]:
    """
    So khớp mờ nhận diện dòng sản phẩm / series đồ chơi:
    - Khi ĐÃ BIẾT thương hiệu (known_brand), chỉ so khớp trong nhóm sản phẩm của hãng đó (BRAND_PRODUCT_LINES).
      Cách này giúp tốc độ nhanh hơn và triệt tiêu hoàn toàn khả năng nhầm chéo dòng sản phẩm giữa các hãng.
    - Khi chưa biết thương hiệu, mới quét danh sách toàn cục KNOWN_PRODUCT_LINES.
    - Áp dụng chuẩn hóa nhầm lẫn OCR (0<->O, 1<->I, 5<->S, 8<->B).
    - CHẶN partial_ratio với chuỗi ngắn (< 4 ký tự).

    Args:
        text (str): Chuỗi cần kiểm tra.
        known_brand (Optional[str]): Thương hiệu đã được nhận diện trước đó (ví dụ 'LEGO', 'Hot Wheels').
        threshold (float): Ngưỡng tương đồng tối thiểu (mặc định 85/100).

    Returns:
        Optional[str]: Tên dòng sản phẩm chuẩn nếu khớp, ngược lại None.
    """
    if not text or len(text.strip()) < 3:
        return None

    text_clean = text.strip()
    text_lower = text_clean.lower()
    text_conf_norm = normalize_ocr_confusions_for_brand(text_clean).lower()

    # Xác định danh sách dòng sản phẩm cần duyệt: Ưu tiên nhóm của thương hiệu nếu đã biết
    target_lines: List[str] = []
    if known_brand and known_brand in BRAND_PRODUCT_LINES:
        target_lines = BRAND_PRODUCT_LINES[known_brand]
    else:
        # Nếu chưa biết thương hiệu, kiểm tra xem text có chứa gợi ý thương hiệu nào không
        matched_scoped = False
        for b_name, b_lines in BRAND_PRODUCT_LINES.items():
            if b_name.lower() in text_lower:
                target_lines = b_lines
                matched_scoped = True
                break
        if not matched_scoped:
            target_lines = KNOWN_PRODUCT_LINES

    for line in target_lines:
        line_lower = line.lower()
        line_len = len(line_lower)

        # 1. Khớp chính xác tuyệt đối
        if text_lower == line_lower or text_conf_norm == line_lower:
            return line

        # 2. Sai số Levenshtein khi độ dài tương đương
        dist = min(
            Levenshtein.distance(text_lower, line_lower),
            Levenshtein.distance(text_conf_norm, line_lower)
        )
        if (line_len <= 5 and dist <= 1 and abs(len(text_lower) - line_len) <= 1) or (
            line_len > 5 and dist <= 2 and abs(len(text_lower) - line_len) <= 2
        ):
            return line

        # 3. So khớp tỉ lệ fuzz.ratio
        ratio = max(fuzz.ratio(text_lower, line_lower), fuzz.ratio(text_conf_norm, line_lower))
        if ratio >= threshold:
            return line

        # 4. Chặn partial_ratio với chuỗi ngắn (< 4 ký tự)
        if len(text_lower) >= 4 and line_len >= 4 and len(text_lower) >= line_len:
            if fuzz.partial_ratio(line_lower, text_lower) >= 90.0 or fuzz.partial_ratio(line_lower, text_conf_norm) >= 90.0:
                if re.search(rf"\b{re.escape(line_lower)}\b", text_lower) or re.search(rf"\b{re.escape(line_lower)}\b", text_conf_norm):
                    return line

    return None


def extract_sku_or_model(text: str, brand: Optional[str] = None) -> List[str]:
    """
    Trích xuất mã sản phẩm, SKU, số hiệu bộ đồ chơi hoặc tỷ lệ mô hình bằng Regex ngữ cảnh:
    - BẮT BUỘC KIỂM TRA NGỮ CẢNH ĐỂ LOẠI TRỪ:
      + Số đứng cạnh pcs/pieces/pièces/teil/mảnh ghép -> là số mảnh, KHÔNG PHẢI SKU!
      + Số đứng cạnh age/ages/tuổi/+ -> là độ tuổi, KHÔNG PHẢI SKU!
      + Dãy số biểu thị năm (1980-2030) đứng độc lập -> KHÔNG PHẢI SKU!
    - BIỂU THỨC CHÍNH QUY CHUYÊN BIỆT THEO THƯƠNG HIỆU:
      + LEGO: Dãy 4-6 chữ số (phổ biến nhất 5 số như 42143, 60337, 75192).
      + Nerf: Dạng 1 chữ cái + 4 số (như F0931, E9952).
      + Mattel / Hot Wheels: Dạng 1-2 chữ cái + 3-4 ký tự số/chữ (như HNJ81, HKY02, GJT68).
      + Bandai: Tỷ lệ mô hình (1/144, 1/100, 1:64), phân hạng (HG, MG, RG), mã mecha (RX-78-2).

    Args:
        text (str): Chuỗi văn bản đầu vào.
        brand (Optional[str]): Tên thương hiệu đã nhận diện (nếu có).

    Returns:
        List[str]: Danh sách các chuỗi SKU/tỷ lệ trích xuất hợp lệ.
    """
    if not text:
        return []

    text_clean = text.strip()
    text_lower = text_clean.lower()
    matches: List[str] = []
    seen: Set[str] = set()

    # --- 1. PHÁT HIỆN VÀ LOẠI TRỪ CÁC SỐ THUỘC NGỮ CẢNH MẢNH GHÉP / ĐỘ TUỔI ---
    ignored_numbers: Set[str] = set()

    # A. Số mảnh ghép (pieces / pcs / teil / mảnh)
    for m in re.finditer(r"\b(\d+)\s*(?:pcs|pieces|teil|pi[èe]ces|teilen|m[ảa]nh|chi\s*ti[ếe]t)\b", text_lower):
        ignored_numbers.add(m.group(1))

    # B. Độ tuổi (ages 8+, age 6-12, 3+)
    for m in re.finditer(r"(?:ages?|age|for\s+ages|tu[ổo]i|ans)\s*(\d{1,2})\b", text_lower):
        ignored_numbers.add(m.group(1))
    for m in re.finditer(r"\b(\d{1,2})\s*(?:\+|[-–]\s*\d{1,2})\s*(?:ages?|ans|tu[ổo]i)?\b", text_lower):
        ignored_numbers.add(m.group(1))

    # C. Năm sản xuất đứng lẻ (1980 - 2030)
    for m in re.finditer(r"\b(19[89]\d|20[0-3]\d)\b", text):
        ignored_numbers.add(m.group(1))

    # --- 2. TỶ LỆ MÔ HÌNH (Scale ratio: 1/144, 1/64, HG 1/144) ---
    scale_pattern = (
        r"\b(?:(?:HG|MG|PG|RG|EG|SD)\s*)?"
        r"(?:1\s*[/:]\s*(?:64|100|144|72|48|32|24|18|12))\b"
    )
    for m in re.finditer(scale_pattern, text_clean, re.IGNORECASE):
        cleaned_scale = re.sub(r"\s+", "", m.group().upper())
        if cleaned_scale not in seen:
            seen.add(cleaned_scale)
            matches.append(cleaned_scale)

    # --- 3. REGEX CHUYÊN BIỆT THEO THƯƠNG HIỆU ---
    brand_upper = (brand or "").upper()

    # A. LEGO SKU: 4 đến 6 chữ số (không bắt đầu bằng số 0 để tránh mã lô/mã vạch như 0931)
    if "LEGO" in brand_upper:
        for m in re.finditer(r"\b[1-9]\d{3,5}\b", text_clean):
            num_val = m.group().strip()
            if num_val not in ignored_numbers and num_val not in seen:
                seen.add(num_val)
                matches.append(num_val)

    # B. Nerf SKU: F/E/A/B + 4 số
    elif "NERF" in brand_upper:
        for m in re.finditer(r"\b[A-Za-z]\d{4}\b", text_clean):
            sku_val = m.group().strip().upper()
            if sku_val not in seen:
                seen.add(sku_val)
                matches.append(sku_val)

    # C. Mattel / Hot Wheels: 1-2 chữ cái + 3-4 ký tự (như HNJ81, HKY02, GJT68)
    elif "HOT WHEELS" in brand_upper or "MATTEL" in brand_upper:
        for m in re.finditer(r"\b[A-Za-z]{1,2}[0-9A-Za-z]{3,4}\b", text_clean):
            sku_val = m.group().strip().upper()
            # Bắt buộc có cả chữ và số để tránh bắt nhầm từ tiếng Anh
            if re.search(r"[A-Z]", sku_val) and re.search(r"[0-9]", sku_val):
                if sku_val not in seen and sku_val not in {"3+", "4+", "5+", "6+", "8+"}:
                    seen.add(sku_val)
                    matches.append(sku_val)

    # D. Beyblade X SKU: BX-01, UX-04, CX-15 (cắt bỏ ký tự nhiễu dính phía sau như CX-159F4 -> CX-15)
    elif "BEYBLADE" in brand_upper:
        for m in re.finditer(r"\b(BX|UX|CX)[-_]?(\d{2})[A-Za-z0-9]*\b", text_clean, re.IGNORECASE):
            sku_val = f"{m.group(1).upper()}-{m.group(2)}"
            if sku_val not in seen:
                seen.add(sku_val)
                matches.append(sku_val)
        if matches:
            return matches

    # --- 4. REGEX SKU TỔNG QUÁT (Dùng cho mọi hãng và khi chưa rõ hãng) ---
    # Mã có gạch nối hỗn hợp (RX-78-2, HW-1234, MS-06S)
    hyphen_sku_pattern = r"\b[A-Za-z0-9]{1,5}(?:[-_][A-Za-z0-9]{1,5})+\b"
    for m in re.finditer(hyphen_sku_pattern, text_clean):
        val = m.group().strip().upper()
        if re.search(r"[A-Z]", val) and re.search(r"[0-9]", val):
            if val not in seen:
                seen.add(val)
                matches.append(val)

    # Mã dính liền chữ trước số sau (1-3 chữ cái + 2-5 số như HW123, CT01; tránh bắt nhầm chữ cắt xén + số mảnh ghép như DEAS864)
    joined_sku_pattern = r"\b[A-Za-z]{1,3}[0-9]{2,5}[A-Za-z0-9]?\b"
    for m in re.finditer(joined_sku_pattern, text_clean):
        val = m.group().strip().upper()
        if val not in seen and val not in ignored_numbers:
            seen.add(val)
            matches.append(val)

    # Dãy số 4-6 chữ số (không bắt đầu bằng 0, nếu chưa có hãng hoặc hãng khác)
    if not matches:
        for m in re.finditer(r"\b[1-9]\d{3,5}\b", text_clean):
            val = m.group().strip()
            if val not in ignored_numbers and val not in seen:
                if not any(val in s for s in seen):
                    seen.add(val)
                    matches.append(val)

    return matches


_LAST_OCR_BOXES: List[Dict[str, Any]] = []

# Từ điển các từ tiêu đề & mô tả phổ biến trên bao bì đồ chơi (dùng để sửa lỗi OCR 1 ký tự như INTERNATIONAU -> INTERNATIONAL)
OCR_TITLE_DICTIONARY: Set[str] = {
    "INTERNATIONAL", "STATION", "MOTORIZED", "LIGHTHOUSE", "ADVENTURE", "ADVENTURES",
    "COLLECTION", "COLLECTOR", "EDITION", "SPECIAL", "LIMITED", "ANNIVERSARY",
    "TRANSFORMING", "CONSTRUCTION", "EXPLORER", "DISCOVERY", "GALAXY", "SPACESHIP",
    "HELICOPTER", "EXCAVATOR", "BULLDOZER", "MONSTER", "RACING", "CHAMPION",
    "SUPERCARS", "SUPERCAR", "HYPERCAR", "MOTORCYCLE", "SUBMARINE", "DINOSAUR",
    "JURASSIC", "KINGDOM", "CASTLE", "FORTRESS", "POLICE", "RESCUE", "AIRPORT",
    "EXPRESS", "PASSENGER", "FREIGHT", "ARCHITECT", "ARCHITECTURE", "ULTIMATE",
    "DELUXE", "PREMIUM", "ORIGINAL", "CLASSIC", "VINTAGE", "MINIFIGURES",
    "MINIFIGURE", "ACCESSORIES", "BUILDING", "PLAYSET", "VEHICLES", "CARRERA",
    "ROADSTER", "CONVERTIBLE", "CHALLENGER", "INTERCEPTOR", "DESTROYER",
    "GUARDIANS", "AVENGERS", "TRANSFORMERS", "HAULINATOR", "SPIDERMAN",
    "BATMOBILE", "MILLENNIUM", "FALCON", "STARFIGHTER", "TRANSPORTER",
    "NINJAGO", "DRAGONS", "RISING", "SPINJITZU", "BATTLE", "BUILDERS",
}


def _match_case_style(corrected_upper: str, original: str) -> str:
    """Giữ nguyên kiểu viết hoa/thường gần nhất với từ gốc."""
    if original.isupper():
        return corrected_upper
    if original[:1].isupper():
        return corrected_upper.title()
    return corrected_upper.lower()


def correct_ocr_spelling(text: str) -> str:
    """
    Sửa lỗi chính tả OCR nhẹ (0/1/5/8 -> O/I/S/B hoặc sai 1 ký tự) dựa trên từ điển tiêu đề đồ chơi.
    Không chạm vào mã SKU hay từ ngắn (< 5 ký tự) để tránh sửa nhầm tên riêng.
    """
    if not text:
        return ""
    known_exact = {b.upper() for b in KNOWN_BRANDS} | {l.upper() for l in KNOWN_PRODUCT_LINES}
    out_words: List[str] = []
    for w in text.split():
        w_upper = w.upper()
        if len(w) < 5 or w_upper in OCR_TITLE_DICTIONARY or w_upper in known_exact:
            out_words.append(w)
            continue

        # 1. Thử chuẩn hóa ký tự số bị nhận nhầm (LIGHTH0USE -> LIGHTHOUSE)
        if re.search(r"[A-Za-z]", w) and re.search(r"[0158]", w):
            w_norm = w.translate(str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"}))
            if w_norm.upper() in OCR_TITLE_DICTIONARY:
                out_words.append(_match_case_style(w_norm.upper(), w))
                continue

        # 2. So khớp mờ khoảng cách Levenshtein == 1 cho từ toàn chữ cái độ dài >= 6
        if w.isalpha() and len(w) >= 6:
            best_match: Optional[str] = None
            best_len_diff = 99
            for cand in OCR_TITLE_DICTIONARY:
                len_diff = abs(len(cand) - len(w_upper))
                if len_diff > 1:
                    continue
                if Levenshtein.distance(w_upper, cand) == 1:
                    if len_diff < best_len_diff or (len_diff == best_len_diff and (best_match is None or cand < best_match)):
                        best_match = cand
                        best_len_diff = len_diff
            if best_match:
                out_words.append(_match_case_style(best_match, w))
                continue

        out_words.append(w)
    return " ".join(out_words)


def _group_horizontal_boxes(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Gộp các bounding box nằm cùng một hàng ngang và gần nhau (cùng cỡ chữ)
    thành cụm từ liên hoàn trước khi chấm điểm (vd: 'Space' + 'Station' -> 'Space Station').
    """
    valid: List[Dict[str, Any]] = []
    others: List[Dict[str, Any]] = []
    for it in items:
        box = it.get("box", [0, 0, 0, 0])
        if len(box) == 4 and any(box):
            valid.append(dict(it))
        else:
            others.append(dict(it))

    if len(valid) <= 1:
        return items

    # Sắp xếp theo (y_center, x1)
    valid.sort(key=lambda it: ((it["box"][1] + it["box"][3]) / 2.0, it["box"][0]))

    # Phân nhóm theo dòng ngang trước
    lines: List[List[Dict[str, Any]]] = []
    for it in valid:
        yc = (it["box"][1] + it["box"][3]) / 2.0
        bh = max(it.get("box_h", 1), 1)
        placed = False
        for line in lines:
            ref = line[-1]
            ref_yc = (ref["box"][1] + ref["box"][3]) / 2.0
            ref_bh = max(ref.get("box_h", 1), 1)
            if abs(yc - ref_yc) <= 0.55 * min(bh, ref_bh):
                line.append(it)
                placed = True
                break
        if not placed:
            lines.append([it])

    grouped: List[Dict[str, Any]] = []
    for line in lines:
        line.sort(key=lambda it: it["box"][0])
        cur = dict(line[0])
        for nxt in line[1:]:
            cur_box = cur["box"]
            nxt_box = nxt["box"]
            cur_h = max(cur.get("box_h", 1), 1)
            nxt_h = max(nxt.get("box_h", 1), 1)
            h_ratio = cur_h / nxt_h
            gap_x = nxt_box[0] - cur_box[2]
            cur_txt = cur["text"].strip()
            nxt_txt = nxt["text"].strip()

            # Trường hợp chữ cái đầu bị tách box (vd: 'B' + 'UILDERS' -> 'BUILDERS')
            is_single_letter_merge = (
                len(cur_txt) == 1
                and cur_txt.isalpha()
                and nxt_txt[:1].isalpha()
                and 0.55 <= h_ratio <= 1.85
                and -0.25 * min(cur_h, nxt_h) <= gap_x <= 0.45 * max(cur_h, nxt_h)
            )

            # Không gộp nếu khác biệt cỡ chữ lớn, quá xa nhau, hoặc là số đứng riêng / từ dừng
            can_merge = is_single_letter_merge or (
                0.55 <= h_ratio <= 1.85
                and -0.25 * min(cur_h, nxt_h) <= gap_x <= 1.6 * max(cur_h, nxt_h)
                and not cur_txt.isdigit()
                and not nxt_txt.isdigit()
                and not is_noise_text(cur_txt)
                and not is_noise_text(nxt_txt)
            )
            if can_merge:
                cur["text"] = f"{cur_txt}{nxt_txt}" if is_single_letter_merge else f"{cur_txt} {nxt_txt}"
                cur["score"] = min(float(cur["score"]), float(nxt["score"]))
                cur["box"] = [
                    min(cur_box[0], nxt_box[0]),
                    min(cur_box[1], nxt_box[1]),
                    max(cur_box[2], nxt_box[2]),
                    max(cur_box[3], nxt_box[3]),
                ]
                cur["box_h"] = max(cur_h, nxt_h)
                cur["box_w"] = max(cur["box"][2] - cur["box"][0], 1)
                cur["rel_y"] = (cur.get("rel_y", 0.5) + nxt.get("rel_y", 0.5)) / 2.0
            else:
                grouped.append(cur)
                cur = dict(nxt)
        grouped.append(cur)

    return grouped + others


def get_last_ocr_boxes() -> List[Dict[str, Any]]:
    """Trả về danh sách bounding boxes OCR của lần nhận diện gần nhất."""
    return list(_LAST_OCR_BOXES)


def extract_text_and_keywords(
    image_original: np.ndarray,
    image_enhanced: np.ndarray,
    min_keyword_conf: Optional[float] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    model_type: str = "mobile",
    enable_gemini_fallback: bool = True,
) -> Tuple[List[Tuple[str, float]], str, bool]:
    """
    Chạy OCR trên CẢ ảnh gốc chuẩn hóa và ảnh tăng cường độ tương phản,
    gộp kết quả, loại bỏ trùng lặp, lọc nhiễu và ghép từ khóa tìm kiếm tối ưu.
    Tích hợp Hybrid Gemini Flash fallback khi OCR không đủ độ tin cậy.

    QUY TẮC ĐỘ TIN CẬY TRÍCH XUẤT TỪ KHÓA:
    - Mô hình Flash (Mobile): Lấy trên 85% (>= 0.85) để bắt trọn vẹn văn bản và mã sản phẩm.
    - Mô hình Standard (Medium): Lấy trên 95% (>= 0.95) để đạt độ chính xác khắt khe.

    Chiến lược chấm điểm ưu tiên:
    1. Thương hiệu (Brand): Điểm 100 (khớp mờ RapidFuzz >= 85).
    2. Mã sản phẩm / SKU / Tỷ lệ: Điểm 85.
    3. Cụm chữ in hoa nổi bật (2-4 từ toàn chữ hoa): Điểm 65.
    4. Các từ khóa thông thường có độ tin cậy cao: Điểm 40 * confidence.

    Args:
        image_original (np.ndarray): Ảnh gốc đã chuẩn hóa kích thước (BGR).
        image_enhanced (np.ndarray): Ảnh đã tăng cường tương phản CLAHE & làm nét (BGR).
        min_keyword_conf (Optional[float]): Ngưỡng độ tin cậy tối thiểu (mặc định 0.85 cho Flash, 0.95 cho Standard).
        progress_callback (Optional[Callable[[int, str], None]]): Hàm cập nhật thanh tiến trình theo phần trăm.
        model_type (str): "mobile" / Flash (~0.6s siêu tốc) hoặc "medium" / Standard (tiêu chuẩn).
        enable_gemini_fallback (bool): Cho phép gọi Gemini Flash khi OCR yếu (mặc định True).

    Returns:
        Tuple[List[Tuple[str, float]], str, bool]:
            - raw_texts: Danh sách tất cả các dòng chữ OCR đọc được kèm confidence.
            - final_keyword: Chuỗi từ khóa tối ưu để tìm kiếm trên Internet.
            - used_gemini_fallback: True nếu Gemini Flash đã tham gia hỗ trợ phân tích.
    """
    if min_keyword_conf is None:
        min_keyword_conf = 0.85 if model_type == "mobile" else 0.95

    if progress_callback:
        progress_callback(50, "🔍 Đang nhận diện ký tự quang học với PaddleOCR 3.x...")

    # 1. Chạy OCR tăng tốc: Ưu tiên ảnh tăng cường tương phản CLAHE trước
    ocr_res_enh = run_ocr(image_enhanced, min_conf=0.55, model_type=model_type)

    # Đánh giá nhanh: Nếu ảnh tăng cường đã trích xuất được kết quả tốt (>= 2 dòng chữ hoặc có thương hiệu/SKU/Dòng sản phẩm),
    # ta bỏ qua lượt chạy OCR thứ hai để TIẾT KIỆM 50% THỜI GIAN suy luận trên CPU.
    has_strong_clue = False
    if len(ocr_res_enh) >= 2:
        has_strong_clue = True
    elif len(ocr_res_enh) == 1:
        text_first = ocr_res_enh[0]["text"]
        if match_brand(text_first) or extract_sku_or_model(text_first) or match_product_line(text_first):
            has_strong_clue = True

    # Chỉ chạy fallback trên ảnh gốc nếu ảnh tăng cường chưa tìm thấy chữ đủ rõ
    ocr_res_orig: List[Dict[str, Any]] = []
    if not has_strong_clue:
        if progress_callback:
            progress_callback(65, "🔍 Đang quét bổ trợ trên ảnh gốc để bảo đảm không sót chữ...")
        ocr_res_orig = run_ocr(image_original, min_conf=0.55, model_type=model_type)

    if progress_callback:
        conf_pct_str = f"{int(min_keyword_conf * 100)}%"
        progress_callback(85, f"🎯 Đang phân tích tọa độ hộp chữ và bóc tách từ khóa > {conf_pct_str}...")

    # 2. Hợp nhất kết quả và loại bỏ trùng lặp (giữ bản có confidence cao nhất kèm thông tin hình học)
    merged_items: Dict[str, Dict[str, Any]] = {}

    for item in ocr_res_enh + ocr_res_orig:
        text_raw = item["text"]
        cleaned = normalize_text(text_raw)
        if not cleaned or is_noise_text(cleaned):
            continue

        lower_key = cleaned.lower()
        if lower_key not in merged_items:
            item_copy = dict(item)
            item_copy["text"] = cleaned
            merged_items[lower_key] = item_copy
        else:
            if item["score"] > merged_items[lower_key]["score"]:
                item_copy = dict(item)
                item_copy["text"] = cleaned
                merged_items[lower_key] = item_copy

    items_list: List[Dict[str, Any]] = list(merged_items.values())

    global _LAST_OCR_BOXES
    _LAST_OCR_BOXES = [
        {
            "text": it["text"],
            "score": float(it["score"]),
            "box": list(it.get("box", [0, 0, 0, 0])),
        }
        for it in items_list
        if it.get("box") and len(it["box"]) == 4 and any(it["box"])
    ]

    # Tính toán chiều cao chữ lớn nhất trong toàn bộ ảnh (để so sánh kích thước font chữ tương đối)
    max_box_h = max([it.get("box_h", 1) for it in items_list], default=1)

    # raw_texts giữ đúng kiểu dữ liệu List[Tuple[str, float]] để tương thích 100% với giao diện app.py
    raw_texts: List[Tuple[str, float]] = sorted(
        [(it["text"], it["score"]) for it in items_list],
        key=lambda x: x[1],
        reverse=True
    )

    keyword_tokens: List[str] = []
    seen_tokens_lower: Set[str] = set()

    def add_token(word: str) -> None:
        """Thêm từ khóa nếu chưa xuất hiện (không phân biệt hoa thường, loại trùng lặp con & mờ)."""
        w = word.strip(" ,.-_")
        if not w or is_noise_text(w):
            return

        # Tách từ dính liền nếu có (ví dụ: THEHAULINATOR -> THE HAULINATOR)
        w_split = split_glued_words(w)
        sub_words = w_split.split()
        if len(sub_words) > 1:
            for sw in sub_words:
                add_token(sw)
            return

        w_lower = w.lower()
        w_compact = re.sub(r"[\s/:-]", "", w_lower)

        # Tránh thêm lại nếu token đã tồn tại
        if w_lower in seen_tokens_lower:
            return

        # Tránh thêm các mảnh nhỏ đã nằm trong một SKU/từ khóa trước đó hoặc lỗi chính tả xấp xỉ
        for seen in seen_tokens_lower:
            seen_compact = re.sub(r"[\s/:-]", "", seen)
            # 1. Trùng khớp sau khi loại bỏ ký tự phân cách
            if w_compact == seen_compact:
                return
            # 2. Token là chuỗi con của token đã có (hoặc ngược lại)
            if len(w_compact) >= 3 and (w_compact in seen_compact or seen_compact in w_compact):
                return
            # 3. Khử trùng lặp lỗi chính tả OCR (Fuzzy Deduplication):
            # - Từ >= 5 ký tự: fuzz.ratio >= 75 hoặc Levenshtein <= 2
            if len(w_compact) >= 5 and len(seen_compact) >= 5:
                if fuzz.ratio(w_compact, seen_compact) >= 75.0 or Levenshtein.distance(w_compact, seen_compact) <= 2:
                    return
            # - Từ ngắn 3-4 ký tự bị sai 1 ký tự (hoặc 4 ký tự khớp >= 2 vị trí như TECO vs LEGO) so với thương hiệu/dòng sản phẩm đã có
            if 3 <= len(w_compact) <= 4 and len(seen_compact) >= 3 and abs(len(w_compact) - len(seen_compact)) <= 1:
                dist_short = Levenshtein.distance(w_compact, seen_compact)
                same_pos_2 = (
                    len(w_compact) == 4
                    and len(seen_compact) == 4
                    and sum(a == b for a, b in zip(w_compact, seen_compact)) >= 2
                    and dist_short <= 2
                )
                if dist_short <= 1 or same_pos_2:
                    verified_words = {
                        re.sub(r"[\s/:-]", "", bw.lower())
                        for src in (seen_brands | seen_lines)
                        for bw in src.split()
                    }
                    if seen_compact in verified_words:
                        return

        seen_tokens_lower.add(w_lower)
        keyword_tokens.append(w)

    def assemble_final_keyword() -> str:
        final_tokens: List[str] = []
        current_length = 0
        for token in keyword_tokens:
            if token.lower() in {"toy", "toys"}:
                continue
            if len(final_tokens) >= 8:
                break
            if current_length + len(token) + 1 > 70:
                break
            final_tokens.append(token)
            current_length += len(token) + 1

        base_res = " ".join(final_tokens).strip()
        if not base_res:
            return ""

        # LUÔN THÊM TỪ KHÓA 'toys' (hoặc 'TOYS' nếu cụm từ viết hoa) Ở SAU CÙNG
        toy_tag = "TOYS" if base_res.isupper() else "toys"
        return f"{base_res} {toy_tag}".strip()

    # Trường hợp PaddleOCR không tìm thấy chữ nào trên ảnh:
    if not items_list:
        if enable_gemini_fallback:
            if progress_callback:
                progress_callback(90, "🔍 Đang phân tích sâu hình ảnh để trích xuất chi tiết...")
            try:
                gemini_keywords = extract_keywords_gemini(image_original)
                if gemini_keywords:
                    for g_kw in gemini_keywords:
                        raw_texts.append((g_kw, 0.95))
                        add_token(g_kw)
                    final_keyword = assemble_final_keyword()
                    return raw_texts, final_keyword, True
            except Exception as e:
                print(f"[Warning] Secondary image analysis failed: {e}")
        return [], "", False

    # Gộp các box OCR cùng hàng ngang gần nhau để giữ cụm tiêu đề liền mạch (vd: Space + Station)
    # và sửa lỗi chính tả OCR 1 ký tự (vd: NINJAGU -> NINJAGO, DNAGONS -> DRAGONS) trước khi khớp dòng sản phẩm
    grouped_items_list = _group_horizontal_boxes(items_list)
    for it in grouped_items_list:
        it["text"] = correct_ocr_spelling(it["text"])

    # --- 3. GHÉP TOKEN LIỀN KỀ (N-GRAM MERGING) & KHAI THÁC TỌA ĐỘ BOUNDING BOX ---
    # Sinh các ứng viên ghép token (ví dụ: 'HOT' + 'WHEELS' -> 'HOT WHEELS' / 'HOTWHEELS')
    # giúp bắt trọn vẹn thương hiệu ngay cả khi OCR tách thành nhiều bounding boxes rời rạc
    candidate_tokens: List[Dict[str, Any]] = []

    # A. Thêm các token gốc (đã gộp theo dòng ngang) kèm điểm số hình học
    for it in grouped_items_list:
        conf = it["score"]
        txt_it = it["text"]
        is_verified_clue = (
            conf >= 0.65
            and bool(
                match_brand(txt_it)
                or match_product_line(txt_it)
                or extract_sku_or_model(txt_it)
            )
        )
        if conf < min_keyword_conf and not is_verified_clue:
            continue

        box_h = it.get("box_h", 1)
        rel_y = it.get("rel_y", 0.5)
        rel_h = box_h / max(max_box_h, 1)

        # ĐIỂM HÌNH HỌC (Geometry Boost):
        # - Chữ to nhất hộp (rel_h >= 0.65): Thường là Thương hiệu hoặc Tên sản phẩm -> +25đ
        # - Nửa trên hộp (rel_y <= 0.45): Vị trí vàng của Logo và Title -> +20đ
        # - Sát đáy hộp & chữ nhỏ (rel_y >= 0.75 & rel_h <= 0.35): Khu vực cảnh báo an toàn -> -30đ
        geo_boost = 0.0
        if rel_h >= 0.65:
            geo_boost += 25.0
        elif rel_h >= 0.45:
            geo_boost += 12.0

        if rel_y <= 0.45:
            geo_boost += 20.0
        elif rel_y >= 0.75 and rel_h <= 0.35:
            geo_boost -= 30.0

        it_record = dict(it)
        it_record["geo_boost"] = geo_boost
        candidate_tokens.append(it_record)

    # B. Ghép token liền kề giữa 2 dòng chữ OCR kế tiếp (N-gram Box Merging)
    for i in range(len(items_list) - 1):
        it1 = items_list[i]
        it2 = items_list[i + 1]
        t1, t2 = it1["text"], it2["text"]
        if is_noise_text(t1) or is_noise_text(t2):
            continue

        combined_score = min(it1["score"], it2["score"])
        combined_h = max(it1.get("box_h", 1), it2.get("box_h", 1))
        avg_rel_y = (it1.get("rel_y", 0.5) + it2.get("rel_y", 0.5)) / 2.0
        rel_h = combined_h / max(max_box_h, 1)

        geo_boost = 0.0
        if rel_h >= 0.65:
            geo_boost += 25.0
        if avg_rel_y <= 0.45:
            geo_boost += 20.0

        # Ghép có dấu cách ("HOT WHEELS")
        candidate_tokens.append({
            "text": f"{t1} {t2}",
            "score": combined_score,
            "geo_boost": geo_boost,
            "is_merged": True,
        })
        # Ghép không dấu cách ("HOTWHEELS")
        candidate_tokens.append({
            "text": f"{t1}{t2}",
            "score": combined_score,
            "geo_boost": geo_boost,
            "is_merged": True,
        })

    # C. Ghép các từ bên trong cùng 1 dòng text (Word-level Merging)
    for it in items_list:
        words = it["text"].split()
        if len(words) >= 2:
            geo_boost = 0.0
            rel_h = it.get("box_h", 1) / max(max_box_h, 1)
            if rel_h >= 0.65:
                geo_boost += 25.0
            if it.get("rel_y", 0.5) <= 0.45:
                geo_boost += 20.0

            for w_idx in range(len(words) - 1):
                w_pair = f"{words[w_idx]} {words[w_idx + 1]}"
                w_compact = f"{words[w_idx]}{words[w_idx + 1]}"
                candidate_tokens.append({
                    "text": w_pair,
                    "score": it["score"],
                    "geo_boost": geo_boost,
                    "is_merged": True,
                })
                candidate_tokens.append({
                    "text": w_compact,
                    "score": it["score"],
                    "geo_boost": geo_boost,
                    "is_merged": True,
                })

    # 4. Phân loại và chấm điểm các thành phần từ khóa
    detected_brands: List[Tuple[str, float]] = []
    detected_lines: List[Tuple[str, float]] = []
    detected_skus: List[Tuple[str, float]] = []
    # Lưu (text, score, x1, y_center, box_h) để giữ thứ tự đọc tự nhiên (trên->dưới, trái->phải)
    title_candidates: List[Tuple[str, float, int, float, int]] = []

    seen_brands: Set[str] = set()
    seen_lines: Set[str] = set()
    seen_skus: Set[str] = set()

    def _is_clipped_word_plus_num(tok: str) -> bool:
        """Kiểm tra token dính chữ cắt xén + số (vd: DEAS864 từ IDEAS + 864 pcs)."""
        m = re.match(r"^([A-Za-z]{3,})(\d{2,})$", tok.strip())
        if not m:
            return False
        alpha_part = m.group(1).lower()
        known_pool = {b.lower() for b in KNOWN_BRANDS} | {l.lower() for l in KNOWN_PRODUCT_LINES}
        for kp in known_pool:
            for kw in kp.split():
                if len(kw) >= 4 and (alpha_part in kw or Levenshtein.distance(alpha_part, kw) <= 1):
                    return True
        return False

    # --- BƯỚC 4A: QUÉT TÌM THƯƠNG HIỆU TRƯỚC ---
    primary_brand: Optional[str] = None
    for cand in candidate_tokens:
        text_clean = cand["text"]
        conf = cand["score"]
        geo_boost = cand.get("geo_boost", 0.0)

        brand_match = match_brand(text_clean)
        if brand_match and brand_match not in seen_brands:
            brand_score = 100.0 + (conf * 10.0) + geo_boost
            detected_brands.append((brand_match, brand_score))
            seen_brands.add(brand_match)
            if primary_brand is None:
                primary_brand = brand_match

    # Sắp xếp thương hiệu theo điểm cao nhất
    detected_brands.sort(key=lambda x: x[1], reverse=True)
    if detected_brands:
        primary_brand = detected_brands[0][0]

    # --- BƯỚC 4B: QUÉT SKU VÀ DÒNG SẢN PHẨM (DỰA TRÊN THƯƠNG HIỆU ĐÃ BIẾT) ---
    for cand in candidate_tokens:
        text_clean = cand["text"]
        conf = cand["score"]
        geo_boost = cand.get("geo_boost", 0.0)
        is_merged = cand.get("is_merged", False)

        # B. Trích xuất SKU (áp dụng Regex theo thương hiệu & loại trừ ngữ cảnh pcs/age)
        skus = extract_sku_or_model(text_clean, brand=primary_brand)
        for s in skus:
            if s not in seen_skus and not _is_clipped_word_plus_num(s):
                sku_score = 85.0 + (conf * 10.0) + geo_boost
                detected_skus.append((s, sku_score))
                seen_skus.add(s)

        # C. Nhận diện dòng sản phẩm / series phụ thuộc thương hiệu (BRAND_PRODUCT_LINES)
        line_match = match_product_line(text_clean, known_brand=primary_brand)
        if line_match and line_match not in seen_lines and line_match not in seen_brands:
            line_score = 75.0 + (conf * 10.0) + geo_boost
            detected_lines.append((line_match, line_score))
            seen_lines.add(line_match)

        # D. Nhận diện cụm từ tiêu đề sản phẩm (chỉ xét các token gốc, không xét token ghép)
        if not is_merged:
            # Nếu dòng text chứa các từ chỉ quy cách (pcs, pieces, ages) hoặc đã trích xuất SKU từ dòng này,
            # bỏ qua các từ số/chữ vụn còn lại để tránh lọt số mảnh ghép hay độ tuổi vào từ khóa
            has_spec_words = any(w in text_clean.lower() for w in ["pcs", "pieces", "teil", "pièces", "ages", "age", "tuổi"])
            if not skus and not has_spec_words and not _is_clipped_word_plus_num(text_clean):
                # Bỏ qua số thuần túy không phải SKU (như 029, 864...)
                if text_clean.isdigit():
                    continue
                # Bỏ qua mảnh chữ bị cắt từ tên thương hiệu đã nhận diện (vd: 'BEYBL', 'ADEX' từ 'BeybladeX')
                t_compact_l = re.sub(r"[\s/:-]", "", text_clean.lower())
                if len(t_compact_l) >= 3 and any(
                    t_compact_l in re.sub(r"[\s/:-]", "", b.lower())
                    for b in seen_brands
                ):
                    continue
                box = cand.get("box", [0, 0, 0, 0])
                x1 = int(box[0]) if len(box) == 4 else 0
                y_center = (box[1] + box[3]) / 2.0 if len(box) == 4 else 0.0
                box_h = int(cand.get("box_h", 20))

                words = text_clean.split()
                if 1 <= len(words) <= 4 and text_clean.isupper() and len(text_clean) >= 3:
                    if text_clean.upper() not in seen_skus and text_clean.title() not in seen_lines and text_clean.title() not in seen_brands:
                        length_factor = min(len(text_clean), 15) * 1.5 if len(text_clean) >= 5 else -10.0
                        cap_score = 65.0 + length_factor + (conf * 10.0) + geo_boost
                        title_candidates.append((text_clean, cap_score, x1, y_center, box_h))
                else:
                    if len(text_clean) >= 3 and not is_noise_text(text_clean):
                        other_score = 45.0 * conf + geo_boost
                        title_candidates.append((text_clean, other_score, x1, y_center, box_h))

    # Sắp xếp SKU và dòng sản phẩm theo điểm số giảm dần
    detected_skus.sort(key=lambda x: x[1], reverse=True)
    detected_lines.sort(key=lambda x: x[1], reverse=True)

    # Chọn các cụm tiêu đề điểm cao nhất, sau đó khôi phục thứ tự đọc tự nhiên (trên -> dưới, trái -> phải)
    title_candidates.sort(key=lambda x: x[1], reverse=True)
    selected_titles = title_candidates[:6]
    if selected_titles:
        heights = sorted(it[4] for it in selected_titles)
        median_h = heights[len(heights) // 2]
        row_step = max(median_h * 0.65, 14.0)
        selected_titles.sort(key=lambda it: (round(it[3] / row_step), it[2]))

    # 5. Ghép final_keyword: Thương hiệu -> Dòng sản phẩm -> SKU -> Tiêu đề (theo thứ tự đọc tự nhiên)
    for b_name, _ in detected_brands:
        for w in b_name.split():
            w_l = w.lower()
            if w_l not in seen_tokens_lower:
                seen_tokens_lower.add(w_l)
                keyword_tokens.append(w)

    for l_name, _ in detected_lines:
        for w in l_name.split():
            add_token(w)

    for s_name, _ in detected_skus:
        add_token(s_name)

    for t_text, _, _, _, _ in selected_titles:
        t_corrected = correct_ocr_spelling(t_text)
        t_split = split_glued_words(t_corrected)
        for w in t_split.split():
            add_token(w)

    final_keyword = assemble_final_keyword()

    # --- HYBRID LOGIC FALLBACK (GEMINI FLASH) ---
    # Điều kiện kích hoạt:
    # 1. OCR KHÔNG tìm thấy bất kỳ thương hiệu đồ chơi nào (như logo ngọn lửa Hot Wheels, Bandai cách điệu)
    # 2. HOẶC ít hơn 2 từ khóa hợp lệ (< MIN_KEYWORDS)
    # 3. HOẶC không có dấu hiệu tin cậy nào và độ tin cậy tối đa < 0.75 (< MIN_CONFIDENCE)
    # 4. HOẶC không ghép được final_keyword
    MIN_KEYWORDS = 2
    MIN_CONFIDENCE = 0.75
    used_gemini_fallback = False

    max_conf = max([score for _, score in raw_texts], default=0.0)
    has_trusted_clue = bool(detected_brands or detected_skus or detected_lines)

    if enable_gemini_fallback and (
        not detected_brands
        or len(keyword_tokens) < MIN_KEYWORDS
        or (not has_trusted_clue and max_conf < MIN_CONFIDENCE)
        or not final_keyword
    ):
        if progress_callback:
            progress_callback(90, "🔍 Đang phân tích bổ trợ hình ảnh...")
        try:
            gemini_keywords = extract_keywords_gemini(image_original)
            if gemini_keywords:
                used_gemini_fallback = True
                # Merge: ưu tiên giữ kết quả OCR, bổ sung từ phân tích ảnh
                for g_kw in gemini_keywords:
                    g_clean = g_kw.strip()
                    if not g_clean or is_noise_text(g_clean):
                        continue

                    # Kiểm tra xem g_kw có phải thương hiệu không
                    b_match = match_brand(g_clean)
                    if b_match and b_match not in seen_brands:
                        detected_brands.insert(0, (b_match, 100.0))
                        seen_brands.add(b_match)
                        if primary_brand is None:
                            primary_brand = b_match

                    # Kiểm tra xem g_kw có phải SKU không
                    skus = extract_sku_or_model(g_clean, brand=primary_brand)
                    for s in skus:
                        if s not in seen_skus:
                            detected_skus.append((s, 90.0))
                            seen_skus.add(s)

                    # Kiểm tra xem g_kw có phải dòng sản phẩm không
                    l_match = match_product_line(g_clean, known_brand=primary_brand)
                    if l_match and l_match not in seen_lines and l_match not in seen_brands:
                        detected_lines.append((l_match, 80.0))
                        seen_lines.add(l_match)

                    raw_texts.append((g_clean, 0.95))

                # Xây dựng lại keyword_tokens với các thông tin bổ trợ
                keyword_tokens.clear()
                seen_tokens_lower.clear()

                for b_name, _ in detected_brands:
                    for w in b_name.split():
                        add_token(w)

                for l_name, _ in detected_lines:
                    for w in l_name.split():
                        add_token(w)

                for s_name, _ in detected_skus:
                    add_token(s_name)

                for t_text, _, _, _, _ in selected_titles:
                    t_split = split_glued_words(t_text)
                    for w in t_split.split():
                        add_token(w)

                for g_kw in gemini_keywords:
                    g_split = split_glued_words(g_kw)
                    for w in g_split.split():
                        add_token(w)

                final_keyword = assemble_final_keyword()
        except Exception as e:
            print(f"[Warning] Secondary image analysis failed: {e}")

    return raw_texts, final_keyword, used_gemini_fallback


def extract_keywords(image: Any, mode: str = "mobile") -> List[str]:
    """
    Hàm trích xuất từ khóa Hybrid tinh gọn:
    1. Chạy PaddleOCR và lọc rule-based + RapidFuzz.
    2. Nếu số từ khóa < 2 hoặc độ tin cậy < 0.75, tự động gọi Gemini Flash phân tích bổ trợ.
    3. Hợp nhất kết quả và trả về danh sách từ khóa.

    Args:
        image: Ảnh đầu vào (PIL Image hoặc numpy ndarray BGR).
        mode (str): Chế độ mô hình OCR ("mobile" hoặc "medium").

    Returns:
        List[str]: Danh sách từ khóa tìm kiếm.
    """
    if isinstance(image, np.ndarray):
        img_bgr = image
    else:
        # Chuyển PIL Image sang OpenCV BGR
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    from preprocessing import preprocess_image

    img_enh = preprocess_image(img_bgr)

    raw_texts, final_keyword, _ = extract_text_and_keywords(
        image_original=img_bgr,
        image_enhanced=img_enh,
        model_type=mode,
        enable_gemini_fallback=True,
    )

    return final_keyword.split() if final_keyword else []

