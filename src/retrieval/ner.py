from pydantic import BaseModel, Field
from typing import List
from langchain_core.language_models.chat_models import BaseChatModel
from src.core.logger import get_logger

logger = get_logger(__name__)

class Entities(BaseModel):
    """Mô hình dữ liệu chứa thông tin các thực thể trích xuất."""
    nodes: List[str] = Field(description="Các thực thể hoặc danh từ chính, ví dụ: tên người, tên công ty.", default_factory=list)
    relationships: List[str] = Field(description="Các động từ hoặc từ chỉ mối quan hệ, ví dụ: làm việc, quen biết.", default_factory=list)


def normalize_entity(entity: str) -> str:
    """
    Chuẩn hóa tên thực thể về dạng Title Case để khớp với dữ liệu trong Neo4j.
    
    Ví dụ:
        "nguyen van a"  -> "Nguyen Van A"
        "NGUYEN VAN A"  -> "Nguyen Van A"
        "  alice  "     -> "Alice"
    
    Args:
        entity (str): Chuỗi thực thể thô từ LLM.
        
    Returns:
        str: Thực thể đã chuẩn hóa.
    """
    # PrimeKG lưu toàn bộ tên thực thể ở dạng chữ thường (vd: 'metformin', 'tp53')
    return entity.strip().lower()


class NERExtractor:
    """
    Trích xuất thực thể từ câu hỏi tiếng Việt (NER) sử dụng LLM.
    Sau khi trích xuất, các thực thể được chuẩn hóa về Title Case để
    tăng khả năng match với dữ liệu trong Neo4j (case-insensitive matching).
    """
    
    def __init__(self, llm_model: BaseChatModel) -> None:
        """
        Khởi tạo extractor.
        
        Args:
            llm_model (BaseChatModel): Mô hình LLM dùng để trích xuất.
        """
        try:
            self.llm = llm_model
            self.extractor = self.llm.with_structured_output(Entities)
            logger.info("Khởi tạo NERExtractor thành công.")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo NERExtractor: {e}")
            raise

    def extract(self, question: str) -> Entities:
        """
        Trích xuất và chuẩn hóa các thực thể và quan hệ từ câu hỏi.
        
        Sau khi LLM trả về kết quả, các thực thể trong `nodes` được
        chuẩn hóa về Title Case để tăng khả năng khớp với dữ liệu Neo4j,
        bất kể người dùng gõ hoa hay thường.
        """
        import time
        retries = 3
        for attempt in range(retries):
            try:
                logger.debug(f"Đang trích xuất NER cho câu hỏi: '{question}'")
                result: Entities = self.extractor.invoke(
                    f"Trích xuất thực thể và quan hệ từ câu hỏi sau: {question}"
                )
                # Chuẩn hóa entities về Title Case để khớp với Neo4j
                normalized_nodes = [normalize_entity(n) for n in result.nodes]
                normalized_rels  = [r.strip().lower() for r in result.relationships]

                normalized = Entities(nodes=normalized_nodes, relationships=normalized_rels)
                logger.debug(f"NER sau chuẩn hóa → nodes={normalized.nodes}, rels={normalized.relationships}")
                return normalized
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "rate_limit_exceeded" in error_str:
                    # Phân biệt quota ngày (PerDay / RPD) vs rate limit phút (PerMinute / RPM)
                    err_lower = error_str.lower()
                    is_daily_quota = (
                        "perday" in err_lower
                        or "per_day" in err_lower
                        or "requests per day" in err_lower
                        or "(rpd)" in err_lower
                    )
                    if is_daily_quota:
                        # Hết quota ngày — retry vô nghĩa, báo lỗi rõ ràng
                        logger.error("NER: Đã hết quota request/ngày (RPD) của API.")
                        raise RuntimeError(
                            f"Đã hết quota request/ngày của LLM API: {error_str}"
                        ) from e
                    elif attempt < retries - 1:
                        # Rate limit phút — chờ rồi retry
                        logger.warning(f"NER: Rate limit tạm thời (429). Chờ 35s... (Lần {attempt+1}/{retries})")
                        time.sleep(35)
                        continue
                logger.warning(f"Lỗi khi trích xuất NER (fallback về rỗng): {e}")
                return Entities(nodes=[], relationships=[])
        return Entities(nodes=[], relationships=[])
