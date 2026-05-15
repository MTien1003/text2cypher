from pydantic import BaseModel, Field
from typing import List
from langchain_core.language_models.chat_models import BaseChatModel
from src.core.logger import get_logger

logger = get_logger(__name__)

class Entities(BaseModel):
    """Mô hình dữ liệu chứa thông tin các thực thể trích xuất."""
    nodes: List[str] = Field(description="Các thực thể hoặc danh từ chính, ví dụ: tên người, tên công ty.", default_factory=list)
    relationships: List[str] = Field(description="Các động từ hoặc từ chỉ mối quan hệ, ví dụ: làm việc, quen biết.", default_factory=list)

class NERExtractor:
    """
    Trích xuất thực thể từ câu hỏi tiếng Việt (NER) sử dụng LLM.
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
        Trích xuất các thực thể và quan hệ từ câu hỏi.
        """
        import time
        retries = 3
        for attempt in range(retries):
            try:
                logger.debug(f"Đang trích xuất NER cho câu hỏi: '{question}'")
                return self.extractor.invoke(f"Trích xuất thực thể và quan hệ từ câu hỏi sau: {question}")
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    if attempt < retries - 1:
                        logger.warning(f"NER: Vượt quota API (429). Chờ 30s... (Lần {attempt+1}/{retries})")
                        time.sleep(30)
                        continue
                logger.warning(f"Lỗi khi trích xuất NER (fallback về rỗng): {e}")
                return Entities(nodes=[], relationships=[])
        return Entities(nodes=[], relationships=[])
