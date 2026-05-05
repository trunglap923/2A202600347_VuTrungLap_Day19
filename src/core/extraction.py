import json
from openai import OpenAI
from src.core.config import OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)

def extract_triples(text):
    prompt = f"""
    Bạn là một chuyên gia về Knowledge Graph. Hãy trích xuất TẤT CẢ các thực thể và quan hệ từ văn bản sau.
    Đặc biệt chú trọng các quan hệ:
    - [Người] LÀ_NHÀ_SÁNG_LẬP_CỦA [Công ty]
    - [Người] LÀ_CEO_CỦA [Công ty]
    - [Người] TỪNG_LÀM_VIỆC_TẠI [Công ty]
    - [Công ty] LÀ_CÔNG_TY_CON_CỦA [Công ty mẹ]
    - [Công ty] CÓ_TRỤ_SỞ_TẠI [Địa danh]
    - [Công ty] HỢP_TÁC_VỚI [Công ty/Tổ chức]
    - [Công ty] SẢN_XUẤT [Sản phẩm]
    - [Sản phẩm] LÀ_CỦA [Công ty]
    
    Văn bản:
    {text}
    
    Trả về kết quả dưới dạng JSON array: [{{"subject": "...", "predicate": "...", "object": "..."}}, ...]
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={ "type": "json_object" }
        )
        result = json.loads(response.choices[0].message.content)
        if isinstance(result, dict) and "triples" in result:
            return result["triples"]
        elif isinstance(result, dict):
            for v in result.values():
                if isinstance(v, list):
                    return v
        return []
    except Exception as e:
        print(f"Extraction error: {e}")
        return []

def get_chunks_from_corpus(file_path):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        corpus = f.read()
    return [b.strip() for b in corpus.split("--- Thực thể:") if b.strip()]

import os # Added missing import
