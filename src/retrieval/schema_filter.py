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
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    if attempt < retries - 1:
                        logger.warning(f"SchemaFilter: Vượt quota API (429). Chờ 30s... (Lần {attempt+1}/{retries})")
                        time.sleep(30)
                        continue
                logger.warning(f"Lỗi khi lọc schema (fallback về schema gốc): {e}")
                return schema
        return schema
