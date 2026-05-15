from src.core.pipeline import AgenticPipeline
from src.database.neo4j_manager import Neo4jManager
from src.generator.cypher_generator import CypherGenerator
from src.retrieval.ner import NERExtractor
from src.retrieval.schema_filter import SchemaFilter
from src.retrieval.few_shot import FewShotRetriever
from src.validation.validator import CypherValidator
from src.validation.self_correction import SelfCorrector
from src.evaluation.logger import PipelineLogger
from langchain_google_genai import ChatGoogleGenerativeAI
from src.core.config import settings

_pipeline_instance = None

def get_pipeline() -> AgenticPipeline:
    """
    Centralized Factory (Nhà máy khởi tạo tập trung).
    Tránh việc lặp code (Copy-Paste) ở nhiều nơi.
    """
    global _pipeline_instance
    if _pipeline_instance is None:
        # Sử dụng model gemini-2.5-flash-lite để có hạn mức Free-Tier cao hơn
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            temperature=0.0,
            google_api_key=settings.GOOGLE_API_KEY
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
