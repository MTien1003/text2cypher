import re

def exact_match(pred: str, target: str) -> bool:
    """ÄÃ¡nh giÃ¡ Exact Match (So khá»›p chÃ­nh xÃ¡c)."""
    def normalize(s: str) -> str:
        s = re.sub(r'\s+', ' ', s.strip()).lower()
        return s.rstrip(';')
    return normalize(pred) == normalize(target)

def google_bleu(pred: str, target: str) -> float:
    """TÃ­nh Jaccard Similarity giá»¯a hai cÃ¢u Cypher (thay tháº¿ Google-BLEU)."""
    set_p = set(pred.lower().split())
    set_t = set(target.lower().split())
    if not set_p and not set_t:
        return 1.0
    if not set_p or not set_t:
        return 0.0
    return len(set_p.intersection(set_t)) / len(set_p.union(set_t))


# ---------------------------------------------------------------------------
# ÄÃ¡nh giÃ¡ dá»±a trÃªn Káº¾T QUáº¢ TRUY Váº¤N (Precision / Recall / F1)
# ---------------------------------------------------------------------------
_IGNORED_KEYS = {"index"}  # 'index' chá»‰ lÃ  id ná»™i bá»™, khÃ´ng mang Ã½ nghÄ©a ngá»¯ nghÄ©a


def _normalize_scalar(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip().lower()


def _flatten_values(obj, nested: bool = False) -> list:
    """
    Duá»—i má»™t record (dict lá»“ng nhau) thÃ nh danh sÃ¡ch cÃ¡c giÃ¡ trá»‹ scalar Ä‘Ã£ chuáº©n hÃ³a.

    Khi truy váº¥n tráº£ vá» nguyÃªn má»™t node (`RETURN n`), giÃ¡ trá»‹ lá»“ng nhau lÃ  dict toÃ n bá»™
    thuá»™c tÃ­nh cá»§a node; ground truth chá»‰ lÆ°u tÃªn (`name`) nÃªn node Ä‘Æ°á»£c Ä‘áº¡i diá»‡n báº±ng `name`.
    """
    if isinstance(obj, dict):
        if nested and "name" in obj:
            return [_normalize_scalar(obj["name"])]
        out = []
        for k, v in obj.items():
            if k in _IGNORED_KEYS:
                continue
            out.extend(_flatten_values(v, nested=True))
        return out
    return [_normalize_scalar(obj)]


def normalize_row(row) -> frozenset:
    """
    Chuẩn hóa 1 dòng kết quả thành tập các giá trị scalar, không phụ thuộc tên cột (alias),
    thứ tự cột, hoa/thường, và bỏ qua trường 'index'.
    """
    return frozenset(_flatten_values(row))


def _rows_match(a: frozenset, b: frozenset) -> bool:
    """
    Hai dòng khớp nếu tập giá trị của dòng này nằm trọn trong dòng kia (không rỗng).
    Nhờ vậy không bị phạt oan khi một bên trả thêm/bớt cột phụ (vd: thêm cột đếm,
    nhãn node) mà vẫn trả về đúng thực thể.
    """
    if not a or not b:
        return a == b
    return a <= b or b <= a


def result_prf(pred_rows, true_rows) -> dict:
    """
    Tính Precision, Recall, F1 giữa kết quả dự đoán và kết quả chuẩn (ground truth)
    ở mức dòng - không quan tâm câu Cypher. Ghép cặp 1-1 giữa các dòng khớp nhau.

    Quy ước:
      - Cả hai rỗng -> P = R = F1 = 1.0
      - Một bên rỗng -> 0.0
    """
    pred = list({normalize_row(r) for r in (pred_rows or [])})
    true = list({normalize_row(r) for r in (true_rows or [])})

    if not pred and not true:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    # Chỉ mục: giá trị -> các dòng chuẩn chứa giá trị đó (để tránh so sánh O(n*m))
    index = {}
    for i, row in enumerate(true):
        for v in row:
            index.setdefault(v, []).append(i)

    used = set()
    tp = 0
    for p in pred:
        if p:
            # Chỉ cần xét các dòng chuẩn chứa giá trị hiếm nhất của dòng dự đoán
            # (nếu dòng chuẩn là tập con của p thì dùng giá trị của chính dòng chuẩn - xử lý ở dưới)
            candidates = min((index.get(v, []) for v in p), key=len)
        else:
            candidates = []
        found = next((i for i in candidates if i not in used and _rows_match(p, true[i])), None)
        if found is None:
            # Trường hợp dòng chuẩn là tập con của dòng dự đoán (dự đoán trả thừa cột)
            for v in p:
                found = next((i for i in index.get(v, []) if i not in used and _rows_match(p, true[i])), None)
                if found is not None:
                    break
        if found is not None:
            used.add(found)
            tp += 1

    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
