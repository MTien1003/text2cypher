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
                    "You are a Neo4j Cypher expert. Use ONLY the node labels, relationship types, and properties present in the provided Schema. "
                    "Return ONLY the raw Cypher query without markdown fences or explanations.\n\n"
                    "MANDATORY RULES:\n"
                    "1. STRICT SCHEMA ADHERENCE: NEVER invent node labels or relationship types (e.g., do NOT invent :when, :used_to_treat, :acts_on). "
                    "Check the Schema carefully (e.g., use :indication for treatments, :target for drug targets, :ppi for protein-protein interactions, "
                    ":side_effect for drug side effects -> :effect_or_phenotype, :associated_with for disease <-> :gene_or_protein biomarkers, "
                    ":has for :drug -> :approval_status, :is_a for :drug -> :category, :linked_to for :disease <-> :exposure).\n"
                    "2. EXACT CASE-INSENSITIVE MATCH FIRST: Always use toLower(n.name) = toLower('...') for entity names (diseases, drugs, genes, phenotypes, anatomies). "
                    "Do NOT use CONTAINS for standard entity names because CONTAINS matches unrelated subtypes and hurts precision. "
                    "Only use CONTAINS if the question explicitly asks for a partial substring match.\n"
                    "3. BIOMEDICAL NORMALIZATION: Normalize obvious typos, possessives, or inflections to standard lowercase PrimeKG terms "
                    "(e.g., \"Parkinson's disease\" -> 'parkinson disease', 'kidneys' -> 'kidney', 'gaseous' -> 'gas' for aggregate_state, "
                    "'alcohol' as an exposure -> 'ethanol', 'epilepsie' -> 'epilepsy', 'iboprofen' -> 'ibuprofen').\n"
                    "4. YES/NO (BOOLEAN) QUESTIONS: If the question is a Yes/No question (starts with 'Is', 'Are', 'Can', 'Does', 'Do', 'Has'), "
                    "return a single boolean value (e.g. RETURN COUNT(...) > 0 AS value or RETURN EXISTS(...) AS value), NOT a list of nodes.\n"
                    "5. COUNT QUESTIONS: If the question asks 'How many...', return COUNT(DISTINCT ...) AS value.\n"
                    "6. MULTIPLE REQUIRED CONDITIONS: When a question lists multiple required symptoms/criteria ('A, B and C'), "
                    "require ALL of them using separate MATCH clauses (AND logic), NOT OR.\n"
                    "7. PERFORMANCE: NEVER use unbounded variable-length paths like [*]; always specify a small upper bound like [*1..2]."
                )),
                ("human", "Schema:\n{schema}\n\n{matched_entities}\nReference examples:\n{examples}\n\nQuestion: {question}\n\nCypher:")
            ])
            
            self.chain = self.prompt | self.llm | StrOutputParser()
            logger.info("Khởi tạo CypherGenerator thành công.")
        except Exception as e:
            logger.error(f"Lỗi khởi tạo LLM cho CypherGenerator: {e}")
            raise

    def generate(self, question: str, schema: str, examples: str = "Không có ví dụ tham khảo.", matched_entities: str = "") -> str:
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
                    "matched_entities": matched_entities,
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
