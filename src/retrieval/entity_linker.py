import re
from typing import List, Dict, Any
from src.database.neo4j_manager import Neo4jManager
from src.core.logger import get_logger

logger = get_logger(__name__)

# Các danh từ quá chung không cần tra thực thể cụ thể trong DB
_GENERIC_TERMS = {
    "disease", "diseases", "drug", "drugs", "medication", "medications",
    "medicine", "medicines", "gene", "genes", "protein", "proteins",
    "gene_or_protein", "treatment", "treatments", "side effect", "side effects",
    "symptom", "symptoms", "phenotype", "phenotypes", "pathway", "pathways",
    "exposure", "exposures", "anatomy", "anatomies", "patient", "patients",
    "human body", "biomarker", "biomarkers", "target", "targets", "use", "uses",
    "indication", "indications", "off-label use", "off-label uses",
}

_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


def _escape_lucene(text: str) -> str:
    return _LUCENE_SPECIAL.sub(r"\\\1", text.strip())


class EntityLinker:
    """
    Ánh xạ các thực thể trích xuất từ NER sang đúng node (label + name)
    đang tồn tại trong Neo4j PrimeKG bằng Full-Text Index (`label_name_ft`).
    """

    def __init__(self, neo4j_mgr: Neo4jManager, index_name: str = "label_name_ft", top_k: int = 3) -> None:
        self.neo4j_mgr = neo4j_mgr
        self.index_name = index_name
        self.top_k = top_k

    def _query_fulltext(self, lucene_query: str, limit: int = 5) -> List[Dict[str, Any]]:
        cypher = (
            "CALL db.index.fulltext.queryNodes($index_name, $q) "
            "YIELD node, score "
            "WHERE score >= 2.0 "
            "RETURN labels(node)[0] AS label, node.name AS name, score "
            "LIMIT $limit"
        )
        try:
            rows = self.neo4j_mgr.execute_query(
                cypher,
                parameters={"index_name": self.index_name, "q": lucene_query, "limit": limit},
            )
            return rows if isinstance(rows, list) else []
        except Exception as e:
            logger.debug(f"Fulltext lookup failed for '{lucene_query}': {e}")
            return []

    def link_entity(self, raw_entity: str) -> List[Dict[str, str]]:
        """Tìm các node (label, name) khớp nhất trong Neo4j cho 1 chuỗi thực thể."""
        term = raw_entity.strip()
        if not term or term.lower() in _GENERIC_TERMS or len(term) < 2:
            return []

        candidates: List[Dict[str, str]] = []
        seen = set()

        def _add(rows: List[Dict[str, Any]]) -> None:
            for r in rows:
                lbl = r.get("label")
                name = r.get("name")
                if lbl and name and (lbl, name) not in seen:
                    seen.add((lbl, name))
                    candidates.append({"label": lbl, "name": name})

        escaped = _escape_lucene(term)
        tokens = re.findall(r"[A-Za-z0-9]+", term.lower())

        # 1. Nếu có 2 từ tách rời (vd 'micro nutrient'), ưu tiên kiểm tra bản ghép liền ('micronutrient*')
        if len(tokens) == 2:
            joined = "".join(tokens)
            _add(self._query_fulltext(f"{joined}*", limit=self.top_k))

        # 2. Tìm bằng Full-Text Index chuẩn (bắt được cả đảo từ như 'atopic dermatitis' -> 'dermatitis, atopic')
        _add(self._query_fulltext(escaped, limit=self.top_k + 2))

        # 3. Nếu là 1 từ và chưa có kết quả khớp chính xác (vd 'anaemia', 'iboprofen', 'epilepsie'), thử fuzzy ~1
        if len(tokens) == 1 and len(tokens[0]) >= 4:
            has_exact = any(c["name"].lower() == tokens[0] for c in candidates)
            if not has_exact:
                _add(self._query_fulltext(f"{tokens[0]}~1", limit=self.top_k))

        return candidates[: self.top_k]

    def link_entities(self, entity_names: List[str]) -> str:
        """
        Ánh xạ danh sách thực thể và trả về chuỗi gợi ý cho LLM.
        Trả về chuỗi rỗng nếu không tìm thấy gợi ý nào.
        """
        if not entity_names:
            return ""

        lines: List[str] = []
        for raw in entity_names:
            matches = self.link_entity(raw)
            if matches:
                formatted = ", ".join(f'(:{m["label"]} {{name: "{m["name"]}"}})' for m in matches)
                lines.append(f'- "{raw}" -> {formatted}')

        if not lines:
            return ""
        return "Matched entities in Neo4j (prefer these exact labels and names when relevant):\n" + "\n".join(lines)
