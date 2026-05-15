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
            
        try:
            explain_query = f"EXPLAIN {cypher}"
            self.neo4j_mgr.execute_query(explain_query)
            logger.debug(f"Cypher hợp lệ: {cypher}")
            return True, "Valid"
        except Exception as e:
            error_msg = str(e)
            logger.debug(f"Phát hiện Cypher không hợp lệ: {error_msg}")
            return False, error_msg
