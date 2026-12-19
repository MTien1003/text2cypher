from typing import Tuple
from src.database.neo4j_manager import Neo4jManager
from src.core.logger import get_logger

logger = get_logger(__name__)

class CypherValidator:
    """
    Kiểm tra tính hợp lệ của Cypher dựa trên ontology và syntax
    bằng cách tận dụng lệnh EXPLAIN của Neo4j.
    """
    
    def __init__(self, neo4j_mgr: Neo4jManager) -> None:
        """
        Khởi tạo Validator.
        
        Args:
            neo4j_mgr (Neo4jManager): Đối tượng quản lý kết nối Neo4j.
        """
        self.neo4j_mgr = neo4j_mgr

    def validate(self, cypher: str) -> Tuple[bool, str]:
        """
        Thực thi EXPLAIN <cypher> để bắt lỗi cú pháp (Syntax) và ontology 
        (Label/Relationship không hợp lệ) mà không ảnh hưởng tới dữ liệu.
        
        Args:
            cypher (str): Câu lệnh Cypher cần kiểm tra.
            
        Returns:
            Tuple[bool, str]: (Đúng/Sai, Thông báo lỗi nếu có).
        """
        # Bỏ qua các lệnh hệ thống hoặc CALL db.schema
        if cypher.upper().startswith("CALL ") or cypher.upper().startswith("SHOW "):
            logger.debug("Bỏ qua validation cho câu lệnh CALL/SHOW.")
            return True, "Valid"
            
        import re
        # Kiểm tra Cypher Injection (Các lệnh có thể thay đổi dữ liệu)
        dangerous_keywords = r"\b(DELETE|DROP|REMOVE|SET|MERGE|CREATE)\b"
        if re.search(dangerous_keywords, cypher, re.IGNORECASE):
            logger.warning(f"Bảo mật: Từ chối truy vấn chứa từ khóa nguy hiểm. Cypher: {cypher}")
            return False, "Bảo mật: Truy vấn chứa từ khóa có thể thay đổi dữ liệu (DELETE, DROP, SET...). Vui lòng chỉ dùng MATCH/RETURN."

        # Chặn đường đi không giới hạn độ sâu [*] gây treo/OOM trên đồ thị lớn
        if re.search(r"\[[^\]]*\*\s*\]", cypher):
            return False, "Lỗi hiệu năng: Không dùng đường đi không giới hạn độ sâu [*]. Hãy giới hạn số bước (ví dụ [*1..2])."

        # Chặn viết hoa cứng trong {name: '...'} (trừ node :category như 'Micronutrients')
        for node_pat in re.findall(r"\([^)]*\{[^}]*name\s*:\s*['\"][^'\"]*[A-Z][^'\"]*['\"][^}]*\}[^)]*\)", cypher):
            if ":category" not in node_pat.lower():
                return False, (
                    f"Lỗi khớp hoa/thường: PrimeKG lưu tên thực thể ở dạng chữ thường, không viết hoa cứng trong `{node_pat}`. "
                    "Hãy dùng `WHERE toLower(n.name) = toLower('...')`."
                )

        # Kiểm tra Ontology (Label & Relationship có tồn tại trong schema không)
        schema = self.neo4j_mgr.get_schema() if hasattr(self.neo4j_mgr, "get_schema") else ""
        if isinstance(schema, str) and schema.strip():
            valid_labels = set(re.findall(r"\(:([A-Za-z_][A-Za-z0-9_]*)\)", schema))
            valid_rels = set(re.findall(r"\[:([A-Za-z_][A-Za-z0-9_]*)\]", schema))

            # Loại bỏ chuỗi literal và property map {...} trước khi trích label/rel
            cleaned = re.sub(r"'[^']*'|\"[^\"]*\"", "", cypher)
            cleaned = re.sub(r"\{[^}]*\}", "", cleaned)

            if valid_rels:
                used_rels = set()
                for m in re.findall(r"\[[^\]]*:([A-Za-z_][A-Za-z0-9_|:]*)", cleaned):
                    for rel in m.split("|"):
                        rel = rel.lstrip(":").strip()
                        if rel:
                            used_rels.add(rel)
                invalid_rels = sorted(used_rels - valid_rels)
                if invalid_rels:
                    return False, (
                        f"Lỗi Ontology: Quan hệ {invalid_rels} không tồn tại trong schema. "
                        f"Chỉ được dùng các quan hệ hợp lệ: {sorted(valid_rels)}."
                    )

            if valid_labels:
                used_labels = set()
                for m in re.findall(r"\([A-Za-z0-9_]*:([A-Za-z_][A-Za-z0-9_:]*)", cleaned):
                    for lbl in m.split(":"):
                        lbl = lbl.strip()
                        if lbl:
                            used_labels.add(lbl)
                invalid_labels = sorted(used_labels - valid_labels)
                if invalid_labels:
                    return False, (
                        f"Lỗi Ontology: Nhãn node {invalid_labels} không tồn tại trong schema. "
                        f"Chỉ được dùng các nhãn hợp lệ: {sorted(valid_labels)}."
                    )
            
        try:
            explain_query = f"EXPLAIN {cypher}"
            self.neo4j_mgr.execute_query(explain_query)
            logger.debug(f"Cypher hợp lệ: {cypher}")
            return True, "Valid"
        except Exception as e:
            error_msg = str(e)
            logger.debug(f"Phát hiện Cypher không hợp lệ: {error_msg}")
            return False, error_msg
