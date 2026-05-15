import re

def exact_match(pred: str, target: str) -> bool:
    """Đánh giá Exact Match (So khớp chính xác)."""
    def normalize(s: str) -> str:
        s = re.sub(r'\s+', ' ', s.strip()).lower()
        return s.rstrip(';')
    return normalize(pred) == normalize(target)

def google_bleu(pred: str, target: str) -> float:
    """Tính Jaccard Similarity giữa hai câu Cypher (thay thế Google-BLEU)."""
    set_p = set(pred.lower().split())
    set_t = set(target.lower().split())
    if not set_p and not set_t:
        return 1.0
    if not set_p or not set_t:
        return 0.0
    return len(set_p.intersection(set_t)) / len(set_p.union(set_t))
