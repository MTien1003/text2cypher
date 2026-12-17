import sys
import os
import json
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.logger import get_logger
from src.evaluation.evaluator import Evaluator
from src.data.dataset_loader import DatasetLoader
from src.evaluation.reporter import EvaluationReporter
from langchain_core.globals import set_llm_cache
# pyrefly: ignore [missing-import]
from langchain_community.cache import SQLiteCache

logger = get_logger(__name__)

DEFAULT_DATASET = os.path.join("data", "evaluation_samples.py")


def main() -> None:
    """Chạy Evaluation Pipeline: đánh giá Precision/Recall/F1 dựa trên kết quả truy vấn."""
    parser = argparse.ArgumentParser(description="Đánh giá Text2Cypher bằng Precision/Recall/F1 trên kết quả đầu ra.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Đường dẫn dataset (.py chứa manual_samples hoặc .json)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ đánh giá N câu đầu tiên (tiết kiệm API quota)")
    parser.add_argument("--start", type=int, default=0, help="Bắt đầu từ vị trí thứ N trong dataset")
    args = parser.parse_args()

    set_llm_cache(SQLiteCache(database_path="llm_cache.db"))
    logger.info("Khởi tạo hệ thống đánh giá Text2Cypher...")

    from src.core.factory import get_pipeline

    try:
        pipeline = get_pipeline()
    except Exception as e:
        logger.error(f"Lỗi khởi tạo (Kiểm tra lại .env): {e}")
        return

    loader = DatasetLoader(args.dataset)
    dataset = loader.load_json() if args.dataset.endswith(".json") else loader.load_python()

    # Chỉ giữ các mẫu có ground truth kết quả (nodes)
    dataset = [d for d in dataset if "nodes" in d]
    dataset = dataset[args.start:]
    if args.limit is not None:
        dataset = dataset[:args.limit]

    evaluator = Evaluator(
        pipeline=pipeline,
        neo4j_mgr=pipeline.neo4j_mgr,
        pipeline_logger=pipeline.pipeline_logger
    )

    logger.info(f"Bắt đầu đánh giá trên {len(dataset)} câu hỏi...")
    results = evaluator.evaluate_dataset(dataset)

    logger.info("========== KẾT QUẢ ĐÁNH GIÁ (SUMMARY) ==========")
    print(json.dumps(results["summary"], indent=4, ensure_ascii=False))

    try:
        reporter = EvaluationReporter(log_dir="logs", results_dir="results")
        log_file_name = pipeline.pipeline_logger.current_log_file.name
        reporter.generate_full_report(log_file_name, results["summary"])
        logger.info("Hoàn tất triển khai Evaluation Harness Artifacts.")
    except Exception as e:
        logger.error(f"Lỗi khi xuất Evaluation Harness: {e}")


if __name__ == "__main__":
    main()
