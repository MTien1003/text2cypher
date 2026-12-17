from src.core.pipeline import AgenticPipeline
from src.database.neo4j_manager import Neo4jManager
from src.generator.cypher_generator import CypherGenerator
from src.retrieval.ner import NERExtractor
from src.retrieval.schema_filter import SchemaFilter
from src.retrieval.few_shot import FewShotRetriever
from src.validation.validator import CypherValidator
from src.validation.self_correction import SelfCorrector
from src.evaluation.logger import PipelineLogger
# pyrefly: ignore [missing-import]
from langchain_groq import ChatGroq
# pyrefly: ignore [missing-import]
from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache
from src.core.config import settings
import os

# Bật SQLite cache: mọi lời gọi LLM trùng lặp sẽ lấy từ cache thay vì gọi API
# => Tiết kiệm đáng kể quota (20 requests/ngày của free tier)
_CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "llm_cache.db")
set_llm_cache(SQLiteCache(database_path=_CACHE_PATH))

_pipeline_instance = None

def get_pipeline() -> AgenticPipeline:
    """
    Centralized Factory (Nhà máy khởi tạo tập trung).
    Tránh việc lặp code (Copy-Paste) ở nhiều nơi.
    """
    global _pipeline_instance
    if _pipeline_instance is None:
        # LLM chạy trên Groq (model cấu hình qua LLM_MODEL trong .env)
        llm = ChatGroq(
            model=settings.LLM_MODEL,
            temperature=0.0,
            api_key=settings.GROQ_API_KEY
        )
        
        neo4j_mgr = Neo4jManager()
        generator = CypherGenerator(llm)
        ner = NERExtractor(llm)
        schema_filter = SchemaFilter(llm)
        
        import json
        import os
        
        examples_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data", "few_shots.json")
        try:
            with open(examples_path, "r", encoding="utf-8") as f:
                examples = json.load(f)
        except Exception:
            examples = []
            
        few_shot = FewShotRetriever(examples)
        validator = CypherValidator(neo4j_mgr)
        corrector = SelfCorrector(llm)
        logger = PipelineLogger("logs")
        
        _pipeline_instance = AgenticPipeline(
            neo4j_mgr=neo4j_mgr,
            generator=generator,
            ner=ner,
            schema_filter=schema_filter,
            few_shot=few_shot,
            validator=validator,
            corrector=corrector,
            pipeline_logger=logger
        )
        
    return _pipeline_instance
