from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from src.retrieval.ner import Entities
from src.core.logger import get_logger

logger = get_logger(__name__)

class SchemaFilter:
    """
    Lọc schema dựa trên các thực thể đã được trích xuất nhằm tối ưu Prompt cho LLM.
    """
    
    def __init__(self, llm_model: BaseChatModel) -> None:
        """
        Khởi tạo bộ lọc Schema.
        
        Args:
            llm_model (BaseChatModel): Mô hình LLM.
        """
        try:
            self.llm = llm_model
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", "Bạn là một trợ lý về Neo4j database. Dựa vào câu hỏi, các thực thể đã trích xuất, và schema gốc, hãy trả về một schema đã được rút gọn (chỉ chứa các Node labels, Relationship types và Properties thực sự liên quan đến câu hỏi). Chỉ trả về nội dung schema rút gọn, không giải thích."),
                ("human", "Câu hỏi: {question}\nThực thể: {entities}\nSchema gốc:\n{schema}\n\nSchema rút gọn:")
            ])
            self.chain = self.prompt | self.llm | StrOutputParser()
            logger.info("Khởi tạo SchemaFilter thành công.")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo SchemaFilter: {e}")
            raise

    def filter(self, question: str, entities: Entities, schema: str) -> str:
        """
        Lọc schema gốc thành schema rút gọn.
        """
        import time
        retries = 3
        for attempt in range(retries):
            try:
                logger.debug(f"Đang lọc schema cho câu hỏi: '{question}'")
                entities_str = entities.model_dump_json()
                filtered_schema = self.chain.invoke({
                    "question": question,
                    "entities": entities_str,
                    "schema": schema
                })
                return filtered_schema
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    is_daily_quota = "PerDay" in error_str or "per_day" in error_str.lower()
                    if is_daily_quota:
                        logger.error("SchemaFilter: Hết quota ngày. Fallback về schema gốc.")
                        return schema  # Fallback ngay, không retry
                    elif attempt < retries - 1:
                        logger.warning(f"SchemaFilter: Rate limit tạm thời. Chờ 35s... (Lần {attempt+1}/{retries})")
                        time.sleep(35)
                        continue
                logger.warning(f"Lỗi khi lọc schema (fallback về schema gốc): {e}")
                return schema
        return schema
