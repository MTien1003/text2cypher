from typing import List, Dict, Any, Optional
# pyrefly: ignore [missing-import]
from langchain_neo4j import Neo4jGraph
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

class Neo4jManager:
    """
    Quản lý kết nối và thực thi truy vấn trên Neo4j sử dụng LangChain.
    """
    
    def __init__(self) -> None:
        """
        Khởi tạo kết nối tới database Neo4j.
        
        Raises:
            ConnectionError: Nếu kết nối thất bại hoặc cấu hình sai.
        """
        try:
            self.graph = Neo4jGraph(
                url=settings.NEO4J_URI,
                username=settings.NEO4J_USERNAME,
                password=settings.NEO4J_PASSWORD
            )
            self.graph.refresh_schema()
            logger.info("Kết nối Neo4j thành công và đã load schema.")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo kết nối Neo4j: {e}")
            raise ConnectionError(f"Không thể kết nối Neo4j: {e}") from e

    def get_schema(self) -> str:
        """
        Lấy cấu trúc schema hiện tại của database.
        
        Returns:
            str: Chuỗi văn bản định dạng mô tả schema của đồ thị.
        """
        try:
            return self.graph.schema
        except Exception as e:
            logger.error(f"Lỗi khi lấy schema: {e}")
            return ""

    def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Thực thi một câu lệnh Cypher lên Neo4j.
        
        Args:
            query (str): Câu lệnh Cypher.
            parameters (Optional[Dict[str, Any]]): Biến tham số cho truy vấn.
            
        Returns:
            List[Dict[str, Any]]: Danh sách bản ghi kết quả.
            
        Raises:
            Exception: Nếu Cypher sai cú pháp hoặc lỗi database.
        """
        try:
            logger.debug(f"Executing Cypher: {query}")
            return self.graph.query(query, params=parameters)
        except Exception as e:
            logger.error(f"Lỗi khi thực thi Cypher: {e}\nQuery: {query}")
            raise
