import sys
import os
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.logger import get_logger
from src.evaluation.evaluator import Evaluator
from src.data.dataset_loader import DatasetLoader
from src.evaluation.reporter import EvaluationReporter
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

logger = get_logger(__name__)

def main() -> None:
    """Hàm chính để chạy toàn bộ Evaluation Pipeline."""
    # Kích hoạt LLM Caching
    set_llm_cache(SQLiteCache(database_path="llm_cache.db"))
    logger.info("Khởi tạo hệ thống đánh giá Text2Cypher...")
    
    from src.core.factory import get_pipeline
    
    try:
        pipeline = get_pipeline()
    except Exception as e:
        logger.error(f"Lỗi khởi tạo (Kiểm tra lại .env): {e}")
        return

    dataset_path = "dataset.json"
    if not os.path.exists(dataset_path):
        logger.warning(f"Không tìm thấy {dataset_path}. Đang tạo dữ liệu mẫu...")
        dummy_data = [
            {"question": "Tìm tất cả User", "cypher": "MATCH (u:User) RETURN u"},
            {"question": "Ai thích phim The Matrix?", "cypher": "MATCH (u:User)-[:LIKES]->(m:Movie {title: 'The Matrix'}) RETURN u"}
        ]
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(dummy_data, f, ensure_ascii=False, indent=2)
            
    loader = DatasetLoader(dataset_path)
    dataset = loader.load_json()
    
    evaluator = Evaluator(
        pipeline=pipeline,
        neo4j_mgr=pipeline.neo4j_mgr,
        pipeline_logger=pipeline.pipeline_logger
    )
    
    logger.info(f"Bắt đầu đánh giá trên {len(dataset)} câu hỏi...")
    results = evaluator.evaluate_dataset(dataset)
    
    logger.info("========== KẾT QUẢ ĐÁNH GIÁ (SUMMARY) ==========")
    print(json.dumps(results["summary"], indent=4, ensure_ascii=False))
    
    # Tạo Evaluation Harness (CSV, JSON, Biểu đồ) lưu vào thư mục results/
    try:
        reporter = EvaluationReporter(log_dir="logs", results_dir="results")
        log_file_name = pipeline.pipeline_logger.current_log_file.name
        reporter.generate_full_report(log_file_name, results["summary"])
        logger.info("Hoàn tất triển khai Evaluation Harness Artifacts.")
    except Exception as e:
        logger.error(f"Lỗi khi xuất Evaluation Harness: {e}")

if __name__ == "__main__":
    main()
