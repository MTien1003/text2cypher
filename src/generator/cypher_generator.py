from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from src.core.logger import get_logger

logger = get_logger(__name__)

class CypherGenerator:
    """
    Sinh truy vấn Cypher từ câu hỏi ngôn ngữ tự nhiên sử dụng mô hình LLM.
    """
    
    def __init__(self, llm_model: BaseChatModel) -> None:
        """
        Khởi tạo CypherGenerator.
        
        Args:
            llm_model (BaseChatModel): Mô hình LLM dùng để sinh Cypher.
        """
        try:
            self.llm = llm_model
            
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", (
                    "Bạn là chuyên gia Neo4j Cypher. Chỉ sử dụng schema được cung cấp. Chỉ trả về truy vấn Cypher thuần túy, không markdown.\n\n"
                    "QUY TẮC BẮT BUỘC:\n"
                    "1. Khi so sánh giá trị chuỗi (string) của property bất kỳ (tên người, tên công ty, địa điểm, v.v.), "
                    "LUÔN LUÔN dùng toLower() ở cả hai vế để so sánh case-insensitive.\n"
                    "   Ví dụ ĐÚNG:  WHERE toLower(p.name) = toLower('nguyen van a')\n"
                    "   Ví dụ SAI:   WHERE p.name = 'nguyen van a'\n"
                    "2. Dùng CONTAINS thay vì = nếu có thể người dùng chỉ nhập một phần tên:\n"
                    "   Ví dụ:  WHERE toLower(p.name) CONTAINS toLower('van a')\n"
                    "3. Không bịa property hay label không có trong schema.\n"
                    "4. Dưới đây có thể là một số ví dụ tương tự để tham khảo."
                )),
                ("human", "Schema:\n{schema}\n\nVí dụ tham khảo:\n{examples}\n\nCâu hỏi: {question}\n\nCypher:")
            ])
            
            self.chain = self.prompt | self.llm | StrOutputParser()
            logger.info("Khởi tạo CypherGenerator thành công.")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo LLM cho CypherGenerator: {e}")
            raise

    def generate(self, question: str, schema: str, examples: str = "Không có ví dụ tham khảo.") -> str:
        """
        Sinh truy vấn Cypher.
        """
        import time  # noqa: PLC0415
        retries = 3
        for attempt in range(retries):
            try:
                logger.info(f"Đang sinh Cypher cho câu hỏi: '{question}'")
                cypher = self.chain.invoke({
                    "schema": schema,
                    "examples": examples,
                    "question": question
                })
                
                import re
                # Trích xuất Cypher bằng Regex (bảo vệ khỏi markdown rườm rà)
                match = re.search(r"```(?:cypher)?(.*?)```", cypher, re.DOTALL | re.IGNORECASE)
                if match:
                    cypher = match.group(1).strip()
                else:
                    cypher = cypher.strip()
                    
                logger.debug(f"Cypher đã sinh: {cypher}")
                return cypher
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    if attempt < retries - 1:
                        logger.warning(f"Vượt quota API (429). Chờ 30 giây rồi thử lại (Lần {attempt + 1}/{retries})...")
                        time.sleep(30)
                        continue
                    else:
                        logger.error("Hết số lần thử lại do giới hạn API.")
                        raise RuntimeError("Lỗi: Đã vượt quá giới hạn gọi API miễn phí của Google (Rate limit). Vui lòng chờ 1 phút rồi thao tác lại.") from e
                else:
                    logger.error(f"Lỗi khi LLM sinh Cypher: {e}")
                    raise RuntimeError(f"Lỗi khi sinh Cypher: {e}") from e
