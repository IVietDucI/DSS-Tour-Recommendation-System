import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import torch
import json
from sentence_transformers import SentenceTransformer, util
import google.generativeai as genai
from unidecode import unidecode

# ==========================================
# CẤU HÌNH TRANG & CÁC CỘT CẦN HIỂN THỊ
# ==========================================
st.set_page_config(page_title="Hệ Thống Gợi Ý Tour", layout="wide")
st.title("Hệ Thống Gợi Ý Tour Du Lịch Thông Minh")

COLS_TO_SHOW = [
    'TenTour', 'DiaDiemKhoiHanh', 'DiemDen', 'SoLuongNgay_ChuanHoa', 
    'LichTrinhKhoiHanh', 'Phuongtien', 'PhanLoai', 
    'GiaTour', 'SoSaoDanhGiaTour', 'SoSaoNhaNghi_KhachSan', 'URL'
]

def remove_accents(text):
    return unidecode(str(text))

# CẤU HÌNH GEMINI (Thêm temperature = 0.0 để kết quả parse luôn cố định giống Console)
import os
from dotenv import load_dotenv
load_dotenv()

my_api_key = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=my_api_key, transport="rest")
llm_model = genai.GenerativeModel("gemini-2.5-flash", generation_config={"temperature": 0.0})

# LOAD SBERT
@st.cache_resource
def load_sbert_model():
    return SentenceTransformer("keepitreal/vietnamese-sbert")

nlp_model = load_sbert_model()

# ==========================================
# PHẦN 1: LOGIC DỮ LIỆU
# Tách 2 hàm riêng biệt:
#   load_data_tab123: DiemDen.fillna('') — TF-IDF không bị nhiễu
#   load_data_tab4:   DiemDen.fillna('Không xác định') — SBERT Context đầy đủ
# ==========================================

@st.cache_data
def load_data_tab123():
    try:
        df = pd.read_csv("No2_fully_cleaned.csv")
    except FileNotFoundError:
        st.error("Lỗi: Không tìm thấy file 'No2_fully_cleaned.csv'. Vui lòng kiểm tra lại!")
        st.stop()

    # *** DiemDen dùng fillna('') — KHÔNG dùng "Không xác định" để TF-IDF sạch ***
    df['DiemDen'] = df['DiemDen'].fillna('')
    for col in ["TenTour", "DiaDiemKhoiHanh", "PhanLoai", "Phuongtien",
                "SoLuongNgay_ChuanHoa", "SoSaoNhaNghi_KhachSan", "SoSaoDanhGiaTour"]:
        if col in df.columns:
            df[col] = df[col].fillna("Không xác định")
    if "GiaTour" in df.columns:
        df["GiaTour"] = pd.to_numeric(df["GiaTour"], errors="coerce")
    else:
        df["GiaTour"] = None
    if "DiaDiemKhoiHanh" not in df.columns:
        df["DiaDiemKhoiHanh"] = "Không xác định"
    for missing_col in ["TenTour", "DiemDen", "Phuongtien", "SoLuongNgay_ChuanHoa",
                        "SoSaoNhaNghi_KhachSan", "SoSaoDanhGiaTour", "PhanLoai"]:
        if missing_col not in df.columns:
            df[missing_col] = ""
    if "URL" in df.columns:
        df["URL"] = df["URL"].fillna("")
    else:
        df["URL"] = ""

    from sklearn.metrics.pairwise import cosine_similarity as _cos_sim
    tfidf_dest = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_dest_matrix = tfidf_dest.fit_transform(df['DiemDen'])

    

    return df, tfidf_dest, tfidf_dest_matrix


@st.cache_data
def load_data_tab4():
    try:
        df = pd.read_csv("No2_fully_cleaned.csv")
    except FileNotFoundError:
        st.error("Lỗi: Không tìm thấy file 'No2_fully_cleaned.csv'!")
        st.stop()

    # 1. Gộp tất cả các cột cần xử lý chuỗi vào một danh sách
    string_cols = ["TenTour", "DiaDiemKhoiHanh", "DiemDen", "PhanLoai", 
                   "Phuongtien", "SoLuongNgay_ChuanHoa", 
                   "SoSaoNhaNghi_KhachSan", "SoSaoDanhGiaTour"]
    
    for col in string_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Không xác định")
        else:
            df[col] = "Không xác định"

    # 2. Xử lý URL và Giá (vẫn giữ logic riêng vì giá trị mặc định khác nhau)
    df["URL"] = df["URL"].fillna("") if "URL" in df.columns else ""
    df["GiaTour"] = pd.to_numeric(df["GiaTour"], errors="coerce") if "GiaTour" in df.columns else None

    # 3. Các hàm bổ trợ (Trích xuất ngày & Build Context)
    def extract_days(text):
        match = re.search(r"(\d+)\s*ngày", str(text), re.IGNORECASE)
        return int(match.group(1)) if match else 0
    
    df["SoNgay_Int"] = df["SoLuongNgay_ChuanHoa"].apply(extract_days)

    def build_desc(row):
        desc = (
            f"{row['TenTour']}. Điểm đi {row['DiaDiemKhoiHanh']}. Điểm đến {row['DiemDen']}. "
            f"Loại hình {row['PhanLoai']}. Lịch trình {row['SoLuongNgay_ChuanHoa']}. "
            f"Phương tiện {row['Phuongtien']}. Khách sạn {row['SoSaoNhaNghi_KhachSan']}. "
            f"Đánh giá tour {row['SoSaoDanhGiaTour']}."
        )
        # Logic gán tag đặc trưng để SBERT bắt keyword tốt hơn
        d_lower = desc.lower()
        if "biển" in d_lower: desc += " Du lịch biển, nghỉ dưỡng, tắm biển, hải sản."
        if any(kw in d_lower for kw in ["chùa", "hành hương", "tâm linh"]): desc += " Du lịch tâm linh, hành hương, lễ chùa, cầu an."
        if any(kw in d_lower for kw in ["núi", "trekking", "sapa", "hà giang"]): desc += " Du lịch núi, khám phá thiên nhiên, leo núi, săn mây."
        if "đảo" in d_lower: desc += " Du lịch đảo, ngắm biển, nghỉ dưỡng."
        return desc

    df["Context"] = df.apply(build_desc, axis=1)
    return df


# KHỞI TẠO DATA
df, tfidf_dest, tfidf_dest_matrix = load_data_tab123()
df_ai = load_data_tab4()

# MÃ HÓA VECTOR SBERT — chỉ dùng df_ai (Tab 4)
@st.cache_data
def encode_embeddings_v3(_df):
    return nlp_model.encode(_df["Context"].tolist(), convert_to_tensor=True)

tour_embeddings = encode_embeddings_v3(df_ai)

# ==========================================
# PHẦN 2: LOGIC TAB 1, 2, 3
# ==========================================
def search_flexible(query, top_n=5):
    from sklearn.metrics.pairwise import cosine_similarity
    query = query.strip().lower()
    if not query:
        return pd.DataFrame(columns=COLS_TO_SHOW), pd.DataFrame(columns=COLS_TO_SHOW)

    query_no_accent = unidecode(query)

    results = df[COLS_TO_SHOW].copy()
    results['DiemDen_clean'] = results['DiemDen'].fillna('').apply(lambda x: unidecode(str(x)).lower())

    def split_destinations(text):
        return [x.strip() for x in re.split(r'[,;]', text) if x.strip()]
    results['DestList'] = results['DiemDen_clean'].apply(split_destinations)

    query_vec = tfidf_dest.transform([query])
    sim_scores = cosine_similarity(query_vec, tfidf_dest_matrix).flatten()
    results['TFIDF_Similarity'] = results.index.map(lambda i: sim_scores[i])

    results['CoGia'] = results['GiaTour'].notna().astype(int)
    results['SoSaoDanhGiaTour_temp'] = pd.to_numeric(results['SoSaoDanhGiaTour'], errors='coerce').fillna(-1)

    results['CoChuaTuKhoa'] = results['DiemDen_clean'].apply(
        lambda x: 1 if query_no_accent in x or query_no_accent.replace(' ','') in x.replace(' ','') else 0
    )
    results = results[results['CoChuaTuKhoa'] > 0].copy()
    results['DoPhuHop'] = results['TFIDF_Similarity']
    results['UuTien1DiaDiem'] = 0
    results = results.sort_values(
        by=['DoPhuHop', 'CoGia', 'SoSaoDanhGiaTour_temp'],
        ascending=[False, False, False])

    pool = results[COLS_TO_SHOW].copy()
    return results[COLS_TO_SHOW].head(top_n), pool

def recommend_psychology(top_n=5):
    temp_df = df.dropna(subset=['GiaTour', 'SoSaoDanhGiaTour']).copy()
    temp_df['SoSaoDanhGiaTour_temp'] = pd.to_numeric(temp_df['SoSaoDanhGiaTour'], errors='coerce').fillna(-1)
    return temp_df.sort_values(by=['SoSaoDanhGiaTour_temp', 'GiaTour'], ascending=[False, True])[COLS_TO_SHOW].head(top_n) 

# ==========================================
# PHẦN 3: LOGIC TAB 4 (DSS - SBERT + GEMINI)
# Tất cả dùng df_ai (fillna Không xác định) — hoàn toàn tách biệt Tab 1-2-3
# ==========================================
def extract_hotel_star(text):
    match = re.search(r"(\d+)", str(text))
    return int(match.group(1)) if match else 0


def destination_match(tour_dest, target_dest, mode='2'):
    if not target_dest: return True
    
    # 1. Khử dấu và viết thường điểm đến người dùng nhập
    target_clean = unidecode(str(target_dest)).lower().strip()
    
    # 2. Tách danh sách điểm đến trong file và khử dấu từng cái
    # Ví dụ: "Hà Nội - Hạ Long" -> ["ha noi", "ha long"]
    tour_dest_list = [unidecode(x.strip()).lower() for x in re.split(r'[,;]|\s*-\s*', str(tour_dest)) if x.strip()]
    
    # 3. So khớp không dấu
    is_contains = target_clean in tour_dest_list or any(target_clean in x for x in tour_dest_list)
    
    if mode == '1': return is_contains and len(tour_dest_list) <= 2
    return is_contains

def departure_match(tour_departure, target_departure):
    if not target_departure: return True
    
    # Khử dấu cả hai bên trước khi so sánh
    target_clean = unidecode(str(target_departure)).lower().strip()
    tour_clean = unidecode(str(tour_departure)).lower().strip()
    
    return target_clean in tour_clean

def build_search_query(data, original_query):
    parts = []
    if data.get("departure"): parts.append(f"khởi hành từ {data['departure']}")
    if data.get("destination"): parts.append(f"điểm đến {data['destination']}")
    if data.get("tour_type"): parts.append(f"loại hình {data['tour_type']}")
    if data.get("days"): parts.append(f"lịch trình {data['days']} ngày")
    if data.get("transport"): parts.append(f"phương tiện {data['transport']}")
    if data.get("hotel_star"): parts.append(f"khách sạn {data['hotel_star']} sao")
    intent_str = data.get("intent")
    if not intent_str or intent_str == "null": intent_str = original_query
    if parts: return f"{intent_str}, " + ", ".join(parts)
    return intent_str

def fallback_parse_query(query):
    query_lower = query.lower()
    days_match = re.search(r"(\d+)\s*ngày", query_lower)
    days = int(days_match.group(1)) if days_match else None

    budget = None
    min_budget = None
    budget_match = re.search(r"(\d+(?:\.\d+)?)\s*(triệu|tr)", query_lower)
    if budget_match:
        amount = int(float(budget_match.group(1)) * 1_000_000)
        # Phân biệt "trên/từ" (min) vs "dưới/tầm/không quá" (max)
        if re.search(r"(trên|từ\s+\d|ít nhất|tối thiểu)", query_lower):
            min_budget = amount
        else:
            budget = amount

    destination, departure = None, None
    all_destinations = set()
    for val in df_ai["DiemDen"].dropna().astype(str):
        parts = [x.strip().lower() for x in re.split(r"[,;]", val) if x.strip()]
        all_destinations.update(parts)
    for dest in sorted(all_destinations, key=len, reverse=True):
        if dest in query_lower:
            destination = dest
            break

    all_departures = set(df_ai["DiaDiemKhoiHanh"].dropna().astype(str).str.lower().str.strip())
    for dep in sorted(all_departures, key=len, reverse=True):
        if dep in query_lower:
            departure = dep
            break

    transport = None
    for t in ["máy bay", "xe khách", "tàu hỏa", "ô tô", "xe bus", "tàu", "thuyền"]:
        if t in query_lower:
            transport = t
            break

    hotel_star = None
    hotel_match = re.search(r"(\d)\s*sao", query_lower)
    if hotel_match:
        hotel_star = int(hotel_match.group(1))

    tour_type = None
    if "biển" in query_lower: tour_type = "du lịch biển"
    elif "tâm linh" in query_lower or "chùa" in query_lower: tour_type = "du lịch tâm linh"
    elif "núi" in query_lower or "săn mây" in query_lower: tour_type = "du lịch núi"

    return {"max_budget": budget, "min_budget": min_budget, "days": days, "departure": departure,
            "destination": destination, "tour_type": tour_type,
            "transport": transport, "hotel_star": hotel_star, "intent": query}

def get_filtered_indices(data, dest_mode):
    all_indices = df_ai.index.tolist()

    def apply_filters(indices, use_departure=True, use_destination=True, 
                      use_budget=True, use_days=True, use_transport=True):
        filtered = indices.copy()
        if use_departure and data.get("departure"):
            filtered = [i for i in filtered if departure_match(df_ai.at[i, "DiaDiemKhoiHanh"], data["departure"])]
        if use_destination and data.get("destination"):
            filtered = [i for i in filtered if destination_match(df_ai.at[i, "DiemDen"], data["destination"], dest_mode)]
        if use_budget and data.get("max_budget"):
            filtered = [i for i in filtered if pd.notna(df_ai.at[i, "GiaTour"]) and df_ai.at[i, "GiaTour"] <= data["max_budget"]]
        if use_budget and data.get("min_budget"):
            filtered = [i for i in filtered if pd.notna(df_ai.at[i, "GiaTour"]) and df_ai.at[i, "GiaTour"] >= data["min_budget"]]
        if use_days and data.get("days"):
            filtered = [i for i in filtered if abs(df_ai.at[i, "SoNgay_Int"] - data["days"]) <= 1]
        if use_transport and data.get("transport"):
            filtered = [i for i in filtered if
                        data["transport"].lower() in str(df_ai.at[i, "Phuongtien"]).lower()]
        return filtered

    has_budget = bool(data.get("max_budget") or data.get("min_budget"))

    if has_budget:
        filter_levels = [
            ("Đủ tất cả điều kiện", dict(use_departure=True,  use_destination=True, use_budget=True, use_days=True,  use_transport=True)),
            ("Bỏ điều kiện ngày",   dict(use_departure=True,  use_destination=True, use_budget=True, use_days=False, use_transport=True)),
            ("Bỏ điểm khởi hành",   dict(use_departure=False, use_destination=True, use_budget=True, use_days=False, use_transport=True)),
            ("Bỏ phương tiện",      dict(use_departure=False, use_destination=True, use_budget=True, use_days=False, use_transport=False)),
        ]
    else:
        filter_levels = [
            ("Đủ tất cả điều kiện", dict(use_departure=True,  use_destination=True,  use_budget=True,  use_days=True,  use_transport=True)),
            ("Bỏ điều kiện giá",    dict(use_departure=True,  use_destination=True,  use_budget=False, use_days=True,  use_transport=True)),
            ("Bỏ điều kiện ngày",   dict(use_departure=True,  use_destination=True,  use_budget=False, use_days=False, use_transport=True)),
            ("Bỏ điểm khởi hành",   dict(use_departure=False, use_destination=True,  use_budget=False, use_days=False, use_transport=True)),
            ("Bỏ phương tiện",      dict(use_departure=False, use_destination=True,  use_budget=False, use_days=False, use_transport=False)),
            ("Chỉ lọc ngữ nghĩa",   dict(use_departure=False, use_destination=False, use_budget=False, use_days=False, use_transport=False)),
        ]

    for level_name, config in filter_levels:
        filtered_indices = apply_filters(all_indices, **config)
        if filtered_indices:
            return filtered_indices, level_name
    return all_indices, "Chỉ lọc ngữ nghĩa"

def convert_order_to_weights(ordered_criteria):
    raw_weights = {"gia": 0, "danhgia": 0, "khachsan": 0, "lichtrinh": 0, "phuongtien": 0}
    n = len(ordered_criteria)
    for i, criterion in enumerate(ordered_criteria): raw_weights[criterion] = n - i
    total = sum(raw_weights.values())
    if total == 0: return raw_weights
    return {k: v / total for k, v in raw_weights.items()}

def calc_price_score(price, max_price):
    if pd.isnull(price) or max_price == 0 or pd.isnull(max_price): return 0
    return max(0, 1 - (price / max_price))

def calc_rating_score(rating):
    rating = pd.to_numeric(rating, errors="coerce")
    return 0 if pd.isnull(rating) else max(0, min(rating / 5, 1))

def calc_hotel_score(star_text):
    return max(0, min(extract_hotel_star(star_text) / 5, 1))

def calc_day_score(tour_days, user_days):
    return 0 if not user_days else 1 / (1 + abs(tour_days - user_days))

def calc_transport_score(tour_transport, user_transport):
    if not user_transport: return 0
    return 1 if user_transport.lower() in str(tour_transport).lower() else 0

def add_criteria_scores(result_df):
    max_price = result_df["GiaTour"].max(skipna=True)
    if pd.isnull(max_price): max_price = 0
    result_df["GiaScore"] = result_df["GiaTour"].apply(lambda x: calc_price_score(x, max_price))
    result_df["DanhGiaScore"] = result_df["SoDanhGiaTour"].apply(calc_rating_score)
    result_df["KhachSanScore"] = result_df["SoSaoKhachSan"].apply(calc_hotel_score)
    result_df["LichTrinhScore"] = result_df.apply(lambda row: calc_day_score(row["SoNgay_Int"], row["UserDays"]), axis=1)
    result_df["PhuongTienScore"] = result_df.apply(lambda row: calc_transport_score(row["PhuongTien"], row["UserTransport"]), axis=1)
    return result_df

def calculate_final_score(result_df, ordered_criteria):
    result_df = result_df.sort_values(by=["DoKhop"], ascending=[False]).head(10).copy()
    if not ordered_criteria:
        result_df["FinalScore"] = result_df["DoKhop"]
        return result_df.head(5)
    weights = convert_order_to_weights(ordered_criteria)
    result_df = add_criteria_scores(result_df)
    result_df["FinalScore"] = (
        weights.get("gia", 0) * result_df["GiaScore"]
        + weights.get("danhgia", 0) * result_df["DanhGiaScore"]
        + weights.get("khachsan", 0) * result_df["KhachSanScore"]
        + weights.get("lichtrinh", 0) * result_df["LichTrinhScore"]
        + weights.get("phuongtien", 0) * result_df["PhuongTienScore"]
    )
    return result_df.sort_values(by=["FinalScore", "DoKhop"], ascending=[False, False]).head(5)



def search_engine_dss(query, ordered_criteria, dest_mode):
    prompt = f"""Bạn là hệ thống phân tích yêu cầu tour du lịch. Hãy đọc câu người dùng và trả về JSON hợp lệ, KHÔNG giải thích gì thêm.

=== QUY TẮC PHÂN TÍCH ===

1. DEPARTURE (điểm khởi hành) = nơi người dùng ĐANG Ở / XUẤT PHÁT:
   - Dấu hiệu: "đi từ [X] ", "khởi hành từ [X]", "khởi hành ở [X]", "tại [X] muốn đi", "xuất phát từ [X]", "xuất phát tại [X]"
   - "tour đi X" → departure=null, destination=X
   - "từ X đi Y" → departure=X, destination=Y

2. DESTINATION (điểm đến) = nơi muốn ĐẾN THĂM:
   - Dấu hiệu: "đi [X]", "tour [X]", "đến [X]", "thăm [X]", "khám phá [X]"

3. BUDGET:
   - "dưới X", "tầm X", "khoảng X", "không quá X", "tối đa X" → max_budget=X*1000000
   - "trên X", "từ X trở lên", "ít nhất X", "tối thiểu X" → min_budget=X*1000000
   - "từ X đến Y", "X-Y triệu" → min_budget=X*1000000, max_budget=Y*1000000
   - "X triệu" đứng một mình → max_budget=X*1000000

4. DAYS: "X ngày", "X ngày Y đêm" → days=X

5. INTENT: Tóm tắt ngắn gọn mục đích chuyến đi, tối ưu cho tìm kiếm ngữ nghĩa

=== VÍ DỤ ===
"tôi muốn đi tour từ hà nội tới đà nẵng tầm 5 triệu"
→ {{"departure":"hà nội","destination":"đà nẵng","max_budget":5000000,"min_budget":null,"days":null,"tour_type":null,"transport":null,"hotel_star":null,"intent":"tour hà nội đà nẵng"}}

"tour đi hà giang dưới 4 triệu"
→ {{"departure":null,"destination":"hà giang","max_budget":4000000,"min_budget":null,"days":null,"tour_type":null,"transport":null,"hotel_star":null,"intent":"tour hà giang"}}

"tour hồ chí minh đi từ hà nội dưới 4 triệu"
→ {{"departure":"hà nội","destination":"hồ chí minh","max_budget":4000000,"min_budget":null,"days":null,"tour_type":null,"transport":null,"hotel_star":null,"intent":"tour hồ chí minh"}}

"tour sapa 3 ngày 2 đêm khách sạn 4 sao tầm 6-8 triệu"
→ {{"departure":null,"destination":"sapa","max_budget":8000000,"min_budget":6000000,"days":3,"tour_type":null,"transport":null,"hotel_star":4,"intent":"tour sapa 3 ngày khách sạn 4 sao"}}

"tìm tour biển đi bằng máy bay dưới 5 triệu"
→ {{"departure":null,"destination":null,"max_budget":5000000,"min_budget":null,"days":null,"tour_type":"du lịch biển","transport":"máy bay","hotel_star":null,"intent":"tour biển máy bay"}}

"tôi ở hà nội muốn đi phú quốc nghỉ dưỡng"
→ {{"departure":"hà nội","destination":"phú quốc","max_budget":null,"min_budget":null,"days":null,"tour_type":"du lịch biển","transport":null,"hotel_star":null,"intent":"tour phú quốc nghỉ dưỡng"}}

"tour hà nội trên 4 triệu"
→ {{"departure":null,"destination":"hà nội","max_budget":null,"min_budget":4000000,"days":null,"tour_type":null,"transport":null,"hotel_star":null,"intent":"tour hà nội"}}

=== FORMAT JSON ===
{{
  "max_budget": số_hoặc_null,
  "min_budget": số_hoặc_null,
  "days": số_hoặc_null,
  "departure": "chuỗi_hoặc_null",
  "destination": "chuỗi_hoặc_null",
  "tour_type": "chuỗi_hoặc_null",
  "transport": "chuỗi_hoặc_null",
  "hotel_star": số_hoặc_null,
  "intent": "chuỗi_tóm_tắt"
}}

Câu người dùng: "{query}"
"""
    try:
        response = llm_model.generate_content(prompt)
        json_str = re.search(r"\{.*\}", response.text, re.DOTALL).group()
        data = json.loads(json_str)
    except Exception:
        data = fallback_parse_query(query)

    # ── Cleanup chạy BẤT KỂ Gemini hay fallback trả về ──

    # Chuẩn hóa: xóa các giá trị "null" dạng chuỗi
    for key in ["departure", "destination", "tour_type", "transport", "intent"]:
        if data.get(key) in ["null", "None", "", "không có", "không xác định"]:
            data[key] = None
    for key in ["max_budget", "days", "hotel_star", "min_budget"]:
        if data.get(key) in ["null", "None", ""]:
            data[key] = None

    # Lớp 1: departure trùng/chứa destination → xóa departure
    dep  = data.get("departure")
    dest = data.get("destination")
    if dep and dest:
        # 1. Chuẩn hóa khoảng trắng và viết thường
        dep_clean  = re.sub(r'\s+', ' ', str(dep).strip().lower())
        dest_clean = re.sub(r'\s+', ' ', str(dest).strip().lower())
        
        # 2. Tạo bản tạm không dấu để so sánh
        dep_no_accent  = unidecode(dep_clean)
        dest_no_accent = unidecode(dest_clean)
        
        # 3. So sánh dựa trên bản không dấu
        if (dep_no_accent == dest_no_accent or 
            dep_no_accent in dest_no_accent or 
            dest_no_accent in dep_no_accent):
            data["departure"] = None

    # Lớp 2: câu không chứa từ khởi hành → ép departure=None


    # 1. Chuyển câu hỏi sang dạng không dấu để quét từ khóa
    query_no_accent = unidecode(query.strip().lower())
    
    # 2. Danh sách từ khóa khởi hành (dạng không dấu)
    keywords = ["tu ", "khoi hanh tu", "xuat phat tu", "di tu ", "tu tp"]
    
    # 3. Kiểm tra xem có từ khóa nào không
    has_departure_keyword = any(kw in query_no_accent for kw in keywords)
    
    # 4. Nếu không có từ khóa, xóa điểm khởi hành AI đã trích xuất
    if not has_departure_keyword:
        data["departure"] = None


    # Lớp 3: pattern đảo ngữ "tour [X] đi từ [Y]" → X=destination, Y=departure
    # 1. Khử dấu câu hỏi để khớp Regex dễ hơn

    # 2. Regex đã bỏ hết dấu tiếng Việt
    reversed_match = re.search(
        r'tour\s+(.+?)\s+(?:di\s+)?tu\s+(.+?)(?:\s+duoi|\s+tren|\s+tam|\s+khoang|\s+\d|$)',
        query_no_accent
    )
    
    if reversed_match:
        # Gán lại từ nhóm đã bắt được
        data["destination"] = reversed_match.group(1).strip()
        data["departure"]   = reversed_match.group(2).strip()

    normalized_query = build_search_query(data, query)
    indices, matched_level = get_filtered_indices(data, dest_mode)

    filtered_embeds = tour_embeddings[indices]
    query_embed = nlp_model.encode(normalized_query, convert_to_tensor=True)
    scores = util.cos_sim(query_embed, filtered_embeds)[0]

    top_k = min(20, len(indices))
    vals, p_idxs = torch.topk(scores, k=top_k)

    res = []
    for v, p in zip(vals, p_idxs):
        real_idx = indices[p.item()]
        row = df_ai.iloc[real_idx]
        res.append({
            "DoKhop": v.item(),
            "TenTour": row.get("TenTour", "Không có"),
            "GiaTour": row.get("GiaTour", None),
            "LichTrinh": row.get("SoLuongNgay_ChuanHoa", "Không xác định"),
            "SoNgay_Int": row.get("SoNgay_Int", 0),
            "SoDanhGiaTour": row.get("SoSaoDanhGiaTour", None),
            "DiaDiemKhoiHanh": row.get("DiaDiemKhoiHanh", "Không xác định"),
            "DiemDen": row.get("DiemDen", "Không xác định"),
            "PhuongTien": row.get("Phuongtien", "Không xác định"),
            "SoSaoKhachSan": row.get("SoSaoNhaNghi_KhachSan", "Không xác định"),
            "PhanLoai": row.get("PhanLoai", "Không xác định"),
            "URL": row.get("URL", ""),
            "UserDays": data.get("days"),
            "UserTransport": data.get("transport")
        })

    result_df = pd.DataFrame(res)
    if result_df.empty:
        return result_df, normalized_query, matched_level, result_df

    pool_df = result_df.copy()
    result_df = calculate_final_score(result_df, ordered_criteria)
    return result_df, normalized_query, matched_level, pool_df


# ==========================================
# PHẦN 4: HÀM HIỂN THỊ DẠNG BLOCK (THẺ)
# ==========================================
def display_tours_as_blocks(res_df, criteria=[]):
    if res_df is None or res_df.empty:
        st.info("Không tìm thấy kết quả phù hợp!")
        return
    
    badge_colors = ['#f0a500', '#a8a8a8', '#cd7f32', '#4a90d9', '#7b68ee']
    badge_icons  = ['🥇', '🥈', '🥉', '🏅', '🏅']

    rows = list(res_df.iterrows())
    for pair_start in range(0, len(rows), 2):
        col_left, col_right = st.columns(2)
        for offset, col in enumerate([col_left, col_right]):
            i = pair_start + offset
            if i >= len(rows):
                break
            _, row = rows[i]
            rank = i + 1

            gia_val = row.get('GiaTour')
            gia = f"{gia_val:,.0f} đ" if pd.notnull(gia_val) else "Liên hệ"

            sao_val = row.get('SoSaoDanhGiaTour', row.get('SoDanhGiaTour'))
            sao_tour = f"{sao_val}/5" if pd.notnull(sao_val) and str(sao_val) not in ['-1', 'Không xác định', 'nan', ''] else "Chưa có"

            ks_val = row.get('SoSaoNhaNghi_KhachSan', row.get('SoSaoKhachSan', ''))
            ks = str(ks_val).strip()
            ks_display = ks if ks not in ['', 'Không xác định', 'nan'] else "Không có"

            loai_tour = str(row.get('PhanLoai', '')).strip()
            loai_tour_display = loai_tour if loai_tour not in ['', 'Không xác định', 'nan'] else "Không có"

            phuong_tien = str(row.get('Phuongtien', row.get('PhuongTien', ''))).strip()
            phuong_tien = phuong_tien if phuong_tien not in ['', 'Không xác định', 'nan'] else "Không có"

            diem_di  = row.get('DiaDiemKhoiHanh', '')
            diem_den = row.get('DiemDen', '')
            tg       = row.get('SoLuongNgay_ChuanHoa', row.get('LichTrinh', ''))
            kd       = row.get('LichTrinhKhoiHanh', 'Đang cập nhật')

            do_khop_str = ''
            if 'DoKhop' in row and 'FinalScore' in row:
                do_khop_str = f" {row['DoKhop']*100:.1f}% khớp &nbsp;|&nbsp; Điểm DSS: {row['FinalScore']:.3f}"

            url_val = str(row.get('URL', '')).strip()
            url_btn = f'<a href="{url_val}" target="_blank" style="display:inline-block;margin-top:6px;padding:5px 14px;background:#1a73e8;color:#fff;border-radius:6px;text-decoration:none;font-size:13px;"> Xem chi tiết tour</a>' if url_val.startswith('http') else ''

            ly_do_str = ''
           
            bc = badge_colors[rank - 1] if rank <= len(badge_colors) else '#888'
            bi = badge_icons[rank - 1]  if rank <= len(badge_icons)  else '🏅'

            with col:
                st.markdown(f"""
<div style="border:1.5px solid {bc};border-radius:12px;padding:14px 16px;margin-bottom:14px;background:rgba(255,255,255,0.03);position:relative;">
<div style="position:absolute;top:-13px;left:14px;background:{bc};color:#fff;padding:2px 12px;border-radius:20px;font-size:12px;font-weight:700;letter-spacing:0.5px;">{bi} TOP {rank}</div>
<div style="font-size:15px;font-weight:700;margin-top:4px;margin-bottom:6px;line-height:1.4;"> {row.get('TenTour','Chưa có tên tour')}</div>
{f'<div style="font-size:11px;color:#aaa;margin-bottom:8px;">{do_khop_str}</div>' if do_khop_str else ''}
<div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;font-size:13px;line-height:1.8;">
<span> <b>Loại:</b> {loai_tour_display}</span>
<span> <b>Phương tiện:</b> {phuong_tien}</span>
<span> <b>Hành trình:</b> {diem_di} ➔ {diem_den}</span>
<span> <b>Khách sạn:</b> {ks_display}</span>
<span> <b>Thời gian:</b> {tg}</span>
<span> <b>Giá:</b> {gia}</span>
<span> <b>Khởi hành:</b> {kd}</span>
<span> <b>Đánh giá:</b> {sao_tour}</span>
</div>
{url_btn}
{ly_do_str}
</div>
""", unsafe_allow_html=True)

# ==========================================
# PHẦN 4b: DASHBOARD PHÂN TÍCH
# ==========================================
def render_dashboard(top5_df, pool_df=None, selected_priorities=[], dest_name=""):
    st.markdown("---")
    st.markdown("## Dashboard Phân Tích Kết Quả")

    if pool_df is None or pool_df.empty:
        dash_tab1, = st.tabs(["📊 Dashboard Top 5 tour"])
        dash_tab2 = None
    else:
        dash_tab1, dash_tab2 = st.tabs([
            "📊 Dashboard Top 5 tour",
            f"🔍 Thống kê tổng quan"
        ])

    with dash_tab1:
        import streamlit.components.v1 as components

        top5 = top5_df.head(5).copy()

        # ── Tên ngắn cho tour ──
        top5['TenTour_Short'] = top5['TenTour'].apply(
            lambda x: str(x)[:25] + '...' if len(str(x)) > 25 else str(x))
        tour_labels = top5['TenTour_Short'].tolist()

        # ── Data giá ──
        gia_data = pd.to_numeric(top5['GiaTour'], errors='coerce').fillna(0).tolist()
        gia_text = [f"{v/1e6:.1f}tr" if v > 0 else "N/A" for v in gia_data]

        # ── Data sao đánh giá ──
        sao_col = 'SoDanhGiaTour' if 'SoDanhGiaTour' in top5.columns else 'SoSaoDanhGiaTour'
        sao_data = pd.to_numeric(top5[sao_col], errors='coerce').fillna(0).tolist()

        # ── Data số ngày ──
        if 'SoNgay_Int' in top5.columns:
            ngay_data = top5['SoNgay_Int'].fillna(0).astype(int).tolist()
        else:
            def get_days_local(text):
                m = re.search(r"(\d+)\s*ngày", str(text), re.IGNORECASE)
                return int(m.group(1)) if m else 0
            ngay_data = top5['SoLuongNgay_ChuanHoa'].apply(get_days_local).tolist()

        # ── Data sao khách sạn ──
        ks_col = 'SoSaoKhachSan' if 'SoSaoKhachSan' in top5.columns else 'SoSaoNhaNghi_KhachSan'
        ks_data = top5[ks_col].apply(extract_hotel_star).tolist()

        

        # ── Heatmap tiêu chí (nếu có) ──
        has_heatmap = bool(selected_priorities and 'FinalScore' in top5.columns)
        score_cols = {'gia':'GiaScore','danhgia':'DanhGiaScore','khachsan':'KhachSanScore',
                      'lichtrinh':'LichTrinhScore','phuongtien':'PhuongTienScore'}
        criteria_display = {'gia':'Giá','danhgia':'Đánh giá','khachsan':'Khách sạn',
                            'lichtrinh':'Lịch trình','phuongtien':'Phương tiện'}
        heatmap_labels = [criteria_display[c] for c in selected_priorities if score_cols.get(c) in top5.columns]
        heatmap_data = []
        for i, (_, r) in enumerate(top5.iterrows()):
            for j, c in enumerate([c for c in selected_priorities if score_cols.get(c) in top5.columns]):
                pct = round(float(r.get(score_cols[c], 0) or 0) * 100, 1)
                heatmap_data.append({"x": j, "y": i, "v": pct})

        heatmap_height = 320 if has_heatmap else 0
        total_height = 750 + heatmap_height

        chart_html = f"""
<style>
  body{{margin:0;font-family:sans-serif;}}
  .cg{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px;}}
  .cb{{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:14px;}}
  .ct{{font-size:13px;font-weight:600;color:#222;margin-bottom:10px;}}
  .lg{{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;}}
  .li{{display:flex;align-items:center;gap:4px;font-size:11px;color:#555;}}
  .ld{{width:10px;height:10px;border-radius:2px;flex-shrink:0;}}
</style>

<div class="cg">
  <div class="cb">
    <div class="ct">Giá tour Top 5</div>
    <div style="position:relative;height:220px;"><canvas id="d1"></canvas></div>
  </div>
  <div class="cb">
    <div class="ct">Đánh giá sao Top 5</div>
    <div style="position:relative;height:220px;"><canvas id="d2"></canvas></div>
  </div>
</div>

<div class="cg">
  <div class="cb">
    <div class="ct">Số ngày Top 5</div>
    <div style="position:relative;height:220px;"><canvas id="d3"></canvas></div>
  </div>
  <div class="cb">
    <div class="ct">Sao khách sạn Top 5</div>
    <div style="position:relative;height:220px;"><canvas id="d4"></canvas></div>
  </div>
</div>


{'<div class="cb"><div class="ct">Mức độ khớp tiêu chí (%)</div><div style="position:relative;height:280px;"><canvas id="d6"></canvas></div></div>' if has_heatmap else ''}

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
const tourLabels = {json.dumps(tour_labels, ensure_ascii=False)};
const giaData = {gia_data};
const saoData = {sao_data};
const ngayData = {ngay_data};
const ksData = {ks_data};
const gridColor = 'rgba(0,0,0,0.05)';

new Chart(document.getElementById('d1'),{{
  type:'bar',
  data:{{labels:tourLabels, datasets:[{{data:giaData,
    backgroundColor:['#f0a500','#f0b832','#f0c85a','#f0d882','#f0e8aa'],
    borderRadius:5,borderSkipped:false}}]}},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}},
      tooltip:{{callbacks:{{label:ctx=>(ctx.parsed.y/1e6).toFixed(2)+'tr đ'}}}}}},
    scales:{{x:{{grid:{{display:false}},ticks:{{maxRotation:20,font:{{size:10}}}}}},
      y:{{grid:{{color:gridColor}},ticks:{{callback:v=>(v/1e6).toFixed(2)+'tr'}}}}}}}}
}});

new Chart(document.getElementById('d2'),{{
  type:'bar',
  data:{{labels:tourLabels, datasets:[{{data:saoData,
    backgroundColor:['#e74c3c','#e8674d','#ec8464','#f0a07b','#f4bc92'],
    borderRadius:5,borderSkipped:false}}]}},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.parsed.y.toFixed(1)+'/5 sao'}}}}}},
    scales:{{x:{{grid:{{display:false}},ticks:{{maxRotation:20,font:{{size:10}}}}}},
      y:{{grid:{{color:gridColor}},min:0,max:5,ticks:{{callback:v=>v+' sao'}}}}}}}}
}});

new Chart(document.getElementById('d3'),{{
  type:'bar',
  data:{{labels:tourLabels, datasets:[{{data:ngayData,
    backgroundColor:['#2ecc71','#48d47e','#62dc8b','#7ce498','#96eca5'],
    borderRadius:5,borderSkipped:false}}]}},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.parsed.y+' ngày'}}}}}},
    scales:{{x:{{grid:{{display:false}},ticks:{{maxRotation:20,font:{{size:10}}}}}},
      y:{{grid:{{color:gridColor}},min:0,suggestedMax:6,ticks:{{stepSize:1,callback:v=>v+' ngày'}}}}}}}}
}});

new Chart(document.getElementById('d4'),{{
  type:'bar',
  data:{{labels:tourLabels, datasets:[{{data:ksData,
    backgroundColor:['#9b59b6','#a96cc0','#b77fca','#c592d4','#d3a5de'],
    borderRadius:5,borderSkipped:false}}]}},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.parsed.y+' sao'}}}}}},
    scales:{{x:{{grid:{{display:false}},ticks:{{maxRotation:20,font:{{size:10}}}}}},
      y:{{grid:{{color:gridColor}},min:0,max:5,ticks:{{stepSize:1,callback:v=>v+' sao'}}}}}}}}
}});

{'new Chart(document.getElementById("d6"), { type:"bar", data:{labels:' + str(heatmap_labels) + ', datasets:[' + ','.join(["{label:'Top "+str(i+1)+"',data:["+",".join([str(next((d["v"] for d in heatmap_data if d["x"]==j and d["y"]==i),0)) for j in range(len(heatmap_labels))])+"],borderRadius:4}" for i in range(len(top5))]) + ']}, options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:true,position:"bottom"}},scales:{x:{grid:{color:gridColor}},y:{grid:{color:gridColor},max:100,ticks:{callback:v=>v+"%"}}}}});' if has_heatmap else ''}
</script>
"""
        components.html(chart_html, height=total_height, scrolling=False)
    
    if dash_tab2 is not None:
        with dash_tab2:
            if pool_df is None or pool_df.empty:
                st.info("Không có dữ liệu tổng quan.")
            else:
                import streamlit.components.v1 as components
                pool = pool_df.copy()

                pt_col = 'PhuongTien' if 'PhuongTien' in pool.columns else 'Phuongtien'

                def chuan_hoa_pt2(text):
                    t = str(text).strip().lower()
                    if t in ['', 'không xác định', 'nan', 'n/a']: return 'Khác'
                    if 'máy bay' in t: return 'Máy bay'
                    if 'tàu hỏa' in t or 'tàu hoả' in t: return 'Tàu hỏa'
                    if 'tàu' in t or 'thuyền' in t or 'du thuyền' in t: return 'Tàu/Thuyền'
                    if 'xe khách' in t or 'xe buýt' in t or 'bus' in t: return 'Xe khách'
                    if 'ô tô' in t or 'xe ô tô' in t: return 'Xe ô tô'
                    return 'Khác'

                pool['PT_Norm'] = pool[pt_col].apply(chuan_hoa_pt2)
                sao_col_pool = 'SoDanhGiaTour' if 'SoDanhGiaTour' in pool.columns else 'SoSaoDanhGiaTour'

                # ── Tính toán data ──
                total = len(pool)
                avg_price = pool['GiaTour'].dropna().mean()
                avg_star = pd.to_numeric(pool[sao_col_pool], errors='coerce').dropna().mean()
                top_pt = pool['PT_Norm'].value_counts()
                top_pt_name = top_pt.index[0] if not top_pt.empty else "N/A"
                top_pt_pct = int(top_pt.iloc[0] / total * 100) if not top_pt.empty else 0
                avg_price_str = f"{avg_price/1_000_000:.1f} triệu" if pd.notna(avg_price) else "N/A"
                avg_star_str = f"{avg_star:.1f}" if pd.notna(avg_star) else "N/A"

                # ── KPI Cards ──
                st.markdown(f"""
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px;">
    <div style="border:1.5px solid #2ecc71;border-radius:10px;padding:14px 16px;background:rgba(46,204,113,0.07);text-align:center;">
        <div style="font-size:22px;">🗺️</div>
        <div style="font-size:28px;font-weight:700;color:#2ecc71;">{total}</div>
        <div style="font-size:12px;color:#aaa;">Tour tìm được</div>
    </div>
    <div style="border:1.5px solid #f0a500;border-radius:10px;padding:14px 16px;background:rgba(240,165,0,0.07);text-align:center;">
        <div style="font-size:22px;">💰</div>
        <div style="font-size:28px;font-weight:700;color:#f0a500;">{avg_price_str}</div>
        <div style="font-size:12px;color:#aaa;">Giá trung bình</div>
    </div>
    <div style="border:1.5px solid #3498db;border-radius:10px;padding:14px 16px;background:rgba(52,152,219,0.07);text-align:center;">
        <div style="font-size:22px;">⭐</div>
        <div style="font-size:28px;font-weight:700;color:#3498db;">{avg_star_str}</div>
        <div style="font-size:12px;color:#aaa;">Sao đánh giá TB</div>
    </div>
    <div style="border:1.5px solid #9b59b6;border-radius:10px;padding:14px 16px;background:rgba(155,89,182,0.07);text-align:center;">
        <div style="font-size:22px;">🚌</div>
        <div style="font-size:26px;font-weight:700;color:#9b59b6;">{top_pt_pct}%</div>
        <div style="font-size:12px;color:#aaa;">{top_pt_name}</div>
    </div>
    </div>
    """, unsafe_allow_html=True)

                # ── Data cho Chart.js ──

                # Giá
                price_labels = ['< 2 triệu', '2–5 triệu', '5–10 triệu', '> 10 triệu']
                price_colors = ['#2ecc71', '#f0a500', '#3498db', '#e74c3c']
                price_num = pd.to_numeric(pool['GiaTour'], errors='coerce').dropna()
                price_seg = pd.cut(price_num, bins=[0,2e6,5e6,10e6,float('inf')], labels=price_labels)
                price_count = price_seg.value_counts().reindex(price_labels).fillna(0)
                total_pool = len(pool) if len(pool) > 0 else 1
                price_data = (price_count / total_pool * 100).round(1).values.tolist()

                # Phương tiện
                ALL_PT = ['Xe ô tô', 'Xe khách', 'Tàu/Thuyền', 'Tàu hỏa', 'Máy bay', 'Khác']
                PT_COLORS = ['#2ecc71', '#e74c3c', '#f0a500', '#9b59b6', '#3498db', '#95a5a6']
                pt_counts = pool['PT_Norm'].value_counts().reindex(ALL_PT).fillna(0)
                pt_data = (pt_counts / total_pool * 100).round(1).values.tolist()

                # Số ngày
                def get_days(text):
                    m = re.search(r"(\d+)\s*ngày", str(text), re.IGNORECASE)
                    return int(m.group(1)) if m else None
                ngay_col_pool = 'SoNgay_Int' if 'SoNgay_Int' in pool.columns else 'SoLuongNgay_ChuanHoa'
                if ngay_col_pool == 'SoNgay_Int':
                    pool['Ngay_Tmp'] = pool['SoNgay_Int']
                else:
                    pool['Ngay_Tmp'] = pool['SoLuongNgay_ChuanHoa'].apply(get_days)
                ngay_dist = pool['Ngay_Tmp'].dropna().astype(int).value_counts().sort_index()
                below6 = ngay_dist.reindex([1,2,3,4,5]).fillna(0)
                below6[6] = ngay_dist[ngay_dist.index > 5].sum()
                ngay_count = below6.astype(int).values.tolist()

                # Sao khách sạn
                ks_col_pool = 'SoSaoNhaNghi_KhachSan' if 'SoSaoNhaNghi_KhachSan' in pool.columns else ('SoSaoKhachSan' if 'SoSaoKhachSan' in pool.columns else None)
                pool['KS_Num'] = pool[ks_col_pool].apply(extract_hotel_star) if ks_col_pool else pd.Series(0, index=pool.index)
                ks_dist = pool['KS_Num'].value_counts().reindex([1,2,3,4,5]).fillna(0)
                ks_data = ks_dist.astype(int).values.tolist()

                # Đánh giá sao
                sao_num = pd.to_numeric(pool[sao_col_pool], errors='coerce').dropna()
                sao_num = sao_num[sao_num > 0].round(0).astype(int)
                sao_dist = sao_num.value_counts().reindex([1,2,3,4,5]).fillna(0)
                sao_count = sao_dist.astype(int).values.tolist()

                # Phân loại tour
                phanloai_col = 'PhanLoai' if 'PhanLoai' in pool.columns else None
                if phanloai_col:
                    ALL_LOAI = sorted(df_ai['PhanLoai'].replace(['Không xác định','nan',''], np.nan).dropna().str.strip().str.title().unique().tolist())
                    pool_loai = pool[phanloai_col].replace(['Không xác định','nan',''], np.nan).dropna().str.strip().str.title()
                    pl_dist = pool_loai.value_counts().reindex(ALL_LOAI).fillna(0)
                    pl_labels = pl_dist.index.tolist()
                    pl_data = pl_dist.values.tolist()
                else:
                    pl_labels, pl_data = [], []

                # ── Render Chart.js ──
                chart_html = f"""
    <style>
    .cg{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px;}}
    .cb{{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:14px;}}
    .ct{{font-size:13px;font-weight:600;color:#222;margin-bottom:2px;}}
    .cs{{font-size:11px;color:#888;margin-bottom:10px;}}
    .lg{{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;}}
    .li{{display:flex;align-items:center;gap:4px;font-size:11px;color:#555;}}
    .ld{{width:10px;height:10px;border-radius:2px;flex-shrink:0;}}
    </style>

    <div class="cg">
    <div class="cb">
        <div class="ct">Phân bổ giá tour tại {dest_name}</div>
        <div class="cs">Tỉ lệ % theo phân khúc giá</div>
        <div style="position:relative;height:200px;"><canvas id="c1"></canvas></div>
        <div class="lg">
        <span class="li"><span class="ld" style="background:#2ecc71"></span>&lt; 2 triệu</span>
        <span class="li"><span class="ld" style="background:#f0a500"></span>2–5 triệu</span>
        <span class="li"><span class="ld" style="background:#3498db"></span>5–10 triệu</span>
        <span class="li"><span class="ld" style="background:#e74c3c"></span>&gt; 10 triệu</span>
        </div>
    </div>
    <div class="cb">
        <div class="ct">Phương tiện phổ biến tại {dest_name}</div>
        <div class="cs">Tỉ lệ phương tiện di chuyển</div>
        <div style="position:relative;height:200px;"><canvas id="c2"></canvas></div>
        <div class="lg">
        <span class="li"><span class="ld" style="background:#2ecc71"></span>Xe ô tô</span>
        <span class="li"><span class="ld" style="background:#e74c3c"></span>Xe khách</span>
        <span class="li"><span class="ld" style="background:#f0a500"></span>Tàu/Thuyền</span>
        <span class="li"><span class="ld" style="background:#9b59b6"></span>Tàu hỏa</span>
        <span class="li"><span class="ld" style="background:#3498db"></span>Máy bay</span>
        <span class="li"><span class="ld" style="background:#95a5a6"></span>Khác</span>
        </div>
    </div>
    </div>

    <div class="cg">
    <div class="cb">
        <div class="ct">Số ngày tour phổ biến tại {dest_name}</div>
        <div class="cs">Phân bổ theo thời gian</div>
        <div style="position:relative;height:200px;"><canvas id="c3"></canvas></div>
    </div>
    <div class="cb">
        <div class="ct">Phân bố sao khách sạn</div>
        <div class="cs">Hạng sao khách sạn</div>
        <div style="position:relative;height:200px;"><canvas id="c4"></canvas></div>
    </div>
    </div>

    <div class="cg">
    <div class="cb">
        <div class="ct">Phân bố đánh giá sao tại {dest_name}</div>
        <div class="cs">Chất lượng tổng thể</div>
        <div style="position:relative;height:200px;"><canvas id="c5"></canvas></div>
    </div>
    <div class="cb">
        <div class="ct">Phân loại tour</div>
        <div class="cs">Các loại hình du lịch</div>
        <div style="position:relative;height:{max(200, len(pl_labels)*36+60)}px;"><canvas id="c6"></canvas></div>
    </div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
    <script>
    const priceData = {price_data};
    const priceLabels = {json.dumps(price_labels, ensure_ascii=False)};
    const priceColors = {json.dumps(price_colors)};
    const ptData = {pt_data};
    const ptColors = {json.dumps(PT_COLORS)};
    const ngayCount = {ngay_count};
    const ksData = {ks_data};
    const saoCount = {sao_count};
    const plLabels = {json.dumps(pl_labels, ensure_ascii=False)};
    const plData = {json.dumps(pl_data)};

    new Chart(document.getElementById('c1'),{{
    type:'doughnut',
    data:{{labels:priceLabels, datasets:[{{data:priceData, backgroundColor:priceColors, borderWidth:2, borderColor:'#fff'}}]}},
    options:{{responsive:true,maintainAspectRatio:false,cutout:'58%',
        plugins:{{legend:{{display:false}},
        tooltip:{{callbacks:{{label:ctx=>ctx.label+': '+ctx.parsed.toFixed(0)+'%'}}}}}}}}
    }});

    new Chart(document.getElementById('c2'),{{
    type:'doughnut',
    data:{{labels:{json.dumps(ALL_PT, ensure_ascii=False)}, datasets:[{{data:ptData, backgroundColor:ptColors, borderWidth:2, borderColor:'#fff'}}]}},
    options:{{responsive:true,maintainAspectRatio:false,cutout:'58%',
        plugins:{{legend:{{display:false}},
        tooltip:{{callbacks:{{label:ctx=>ctx.label+': '+ctx.parsed.toFixed(0)+'%'}}}}}}}}
    }});

    new Chart(document.getElementById('c3'),{{
    type:'bar',
    data:{{labels:['1 ngày','2 ngày','3 ngày','4 ngày','5 ngày','6+'],
        datasets:[{{data:ngayCount,backgroundColor:'#3498db',borderRadius:5,borderSkipped:false}}]}},
    options:{{responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{display:false}},datalabels:{{display:false}},
        tooltip:{{callbacks:{{label:ctx=>ctx.parsed.y+' tour'}}}}}},
        scales:{{x:{{grid:{{display:false}}}},y:{{grid:{{color:'rgba(0,0,0,0.05)'}},ticks:{{stepSize:1,callback:v=>v+' tour'}}}}}}}}
    }});

    new Chart(document.getElementById('c4'),{{
    type:'bar',
    data:{{labels:['1 sao','2 sao','3 sao','4 sao','5 sao'],
        datasets:[{{data:ksData,backgroundColor:['#95a5a6','#95a5a6','#f0a500','#2ecc71','#2ecc71'],borderRadius:5,borderSkipped:false}}]}},
    options:{{responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.parsed.y+' tour'}}}}}},
        scales:{{x:{{grid:{{display:false}}}},y:{{grid:{{color:'rgba(0,0,0,0.05)'}},ticks:{{stepSize:1,callback:v=>v+' tour'}}}}}}}}
    }});

    new Chart(document.getElementById('c5'),{{
    type:'bar',
    data:{{labels:['1★','2★','3★','4★','5★'],
        datasets:[{{data:saoCount,backgroundColor:['#95a5a6','#7f8c8d','#f0a500','#2ecc71','#1abc9c'],borderRadius:5,borderSkipped:false}}]}},
    options:{{responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.parsed.y+' tour'}}}}}},
        scales:{{x:{{grid:{{display:false}}}},y:{{grid:{{color:'rgba(0,0,0,0.05)'}},ticks:{{stepSize:1,callback:v=>v+' tour'}}}}}}}}
    }});

    new Chart(document.getElementById('c6'),{{
    type:'bar',
    data:{{labels:plLabels,
        datasets:[{{data:plData,backgroundColor:'#1D9E75',borderRadius:5,borderSkipped:false}}]}},
    options:{{responsive:true,maintainAspectRatio:false,indexAxis:'y',
        plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.parsed.x+' tour'}}}}}},
        scales:{{x:{{grid:{{color:'rgba(0,0,0,0.05)'}}}},y:{{grid:{{display:false}},ticks:{{font:{{size:11}}}}}}}}}}
    }});
    </script>
    """
                components.html(chart_html, height=950, scrolling=False)

# ==========================================
# PHẦN 5: GIAO DIỆN NGƯỜI DÙNG (UI)
# ==========================================

tab1, tab2, tab4 = st.tabs([
    "Tìm kiếm cơ bản", 
    "Tour Ngon - Bổ - Rẻ", 
    "Trợ lý AI Quyết định"
])

with tab1:
    st.subheader("Tìm kiếm tour theo điểm đến linh hoạt")
    query = st.text_input("Nhập điểm đến bạn muốn tìm (VD: Sapa)", key="search_query")
    if st.button("Tìm kiếm", type="primary", key="btn_tab1"):
        if not query: st.warning("Vui lòng nhập điểm đến!")
        else:
            res_tab1, pool_tab1 = search_flexible(query, top_n=5)
            display_tours_as_blocks(res_tab1)
            if not res_tab1.empty:
                render_dashboard(res_tab1, pool_df=pool_tab1, dest_name=query)

with tab2:
    st.subheader("Các tour đánh giá tốt nhất và rẻ nhất")
    if st.button("Xem danh sách", type="primary", key="btn_tab2"):
        res_tab2 = recommend_psychology(top_n=5)
        display_tours_as_blocks(res_tab2)
        if not res_tab2.empty:
            render_dashboard(res_tab2, pool_df=None, dest_name="điểm đến")



with tab4:
    st.subheader(" Hệ Thống Hỗ Trợ Quyết Định")
    st.write("Nhập câu hỏi bằng ngôn ngữ tự nhiên. Ví dụ: *'Tour đi hà nội dưới 4 triệu'*")
    
    query_ai = st.text_area("Bạn muốn đi du lịch thế nào?", height=100)
    
    col_a, col_b = st.columns(2)
    with col_a:
        dest_mode_ai = st.radio(
            "Kiểu đi:", 
            ["Đi liên tuyến (Nhiều tỉnh ghép)", "Chỉ đi chuyên sâu (Đúng 1 tỉnh)"], 
            key="m4",
            index=1 # Mặc định chọn 1 giống console
        )
    with col_b:
        # Nhấn mạnh hướng dẫn cho người dùng
        st.write("Tiêu chí chọn TRƯỚC sẽ được ưu tiên CAO HƠN")
        
        options = ["gia", "danhgia", "khachsan", "lichtrinh", "phuongtien"]
        display_names = ["Giá", "Số đánh giá tour", "Số sao khách sạn", "Lịch trình", "Phương tiện di chuyển"]
        selected_priorities = st.multiselect(
            "Thứ tự ưu tiên:", 
            options, 
            format_func=lambda x: display_names[options.index(x)]
        )

    if st.button("AI Tìm Kiếm", type="primary", key="btn_tab4"):
        if not query_ai:
            st.warning("Vui lòng nhập yêu cầu của bạn!")
        else:
            with st.spinner("Đang quét dữ liệu tour..."):
                dest_m = '1' if "chuyên sâu" in dest_mode_ai else '2'
                results_ai, norm_query, matched_level, pool_df = search_engine_dss(query_ai, selected_priorities, dest_m)
                
                # Hiển thị mức lọc theo ý người dùng (Bỏ bảng JSON đi)
                st.info(f"**Truy vấn đã chuẩn hóa:** {norm_query} | **Mức lọc đang dùng:** {matched_level}")
                
                st.markdown("### Kết Quả Tìm Kiếm Tối Ưu Nhất:")
                display_tours_as_blocks(results_ai, criteria=selected_priorities)

             
                if not results_ai.empty:
                    render_dashboard(results_ai, pool_df=pool_df, selected_priorities=selected_priorities, dest_name="địa điểm")