from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from src.core.logger import get_logger

logger = get_logger(__name__)

class SelfCorrector:
    """
    Sửa lỗi truy vấn Cypher bằng LLM dựa trên Exception từ database.
    """
    
    def __init__(self, llm_model: BaseChatModel) -> None:
        """
        Khởi tạo SelfCorrector.
        
        Args:
            llm_model (BaseChatModel): Mô hình LLM.
        """
        try:
            self.llm = llm_model
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", "Bạn là chuyên gia Neo4j Cypher. Truy vấn Cypher mà bạn viết ra trước đó bị lỗi. Dựa trên câu hỏi gốc, schema, truy vấn lỗi và thông báo lỗi dưới đây, hãy sửa lại và CHỈ trả về đúng câu lệnh Cypher đã sửa. KHÔNG bọc trong markdown block hay giải thích gì thêm."),
                ("user", "Câu hỏi: {question}\nSchema: {schema}\nCypher lỗi: {wrong_cypher}\nThông báo lỗi: {error_msg}")
            ])
            self.chain = self.prompt | self.llm | StrOutputParser()
            logger.info("Khởi tạo SelfCorrector thành công.")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo SelfCorrector: {e}")
            raise

    def correct(self, question: str, schema: str, wrong_cypher: str, error_msg: str) -> str:
        """
        Sửa câu lệnh Cypher dựa trên lỗi.
        
        Args:
            question (str): Câu hỏi của người dùng.
            schema (str): Lược đồ database.
            wrong_cypher (str): Câu lệnh Cypher bị lỗi.
            error_msg (str): Chi tiết thông báo lỗi từ database.
            
        Returns:
            str: Câu lệnh Cypher đã sửa.
        """
        try:
            logger.info("Đang gọi LLM để sửa lỗi truy vấn...")
            cypher = self.chain.invoke({
                "question": question,
                "schema": schema,
                "wrong_cypher": wrong_cypher,
                "error_msg": error_msg
            })
            
            import re
            # Trích xuất Cypher bằng Regex để chống lỗi parse
            match = re.search(r"```(?:cypher)?(.*?)```", cypher, re.DOTALL | re.IGNORECASE)
            if match:
                cypher = match.group(1).strip()
            else:
                cypher = cypher.strip()
                
            logger.debug(f"Cypher sau khi sửa: {cypher}")
            return cypher
        except Exception as e:
            logger.error(f"Lỗi khi LLM tự sửa Cypher: {e}")
            # Nếu không sửa được, trả về câu cũ (fallback)
            return wrong_cypher
