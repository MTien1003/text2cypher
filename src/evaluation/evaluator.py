import time
from typing import List, Dict, Any, Optional
from src.database.neo4j_manager import Neo4jManager
from src.core.pipeline import AgenticPipeline
from src.evaluation.metrics import result_prf
from src.evaluation.logger import PipelineLogger
from src.core.logger import get_logger

logger = get_logger(__name__)

class Evaluator:
    """
    Điều phối đánh giá trên một Dataset thông qua Unified Pipeline.

    Đánh giá dựa trên KẾT QUẢ ĐẦU RA (so sánh với `nodes` - kết quả chuẩn trong dataset)
    bằng Precision / Recall / F1, không so sánh câu lệnh Cypher.
    """

    def __init__(
        self,
        pipeline: AgenticPipeline,
        neo4j_mgr: Neo4jManager,
        pipeline_logger: PipelineLogger
    ) -> None:
        self.pipeline = pipeline
        self.neo4j_mgr = neo4j_mgr
        self.pipeline_logger = pipeline_logger

    @staticmethod
    def _expected_rows(item: Dict[str, Any]) -> List[Dict[str, Any]]:
        return item.get("nodes") or []

    def evaluate_dataset(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Args:
            dataset: Danh sách mẫu, mỗi mẫu có `question` và `nodes` (kết quả chuẩn).

        Returns:
            Dict gồm `summary` (macro-average) và `details` (từng câu).
        """
        logger.info(f"Bắt đầu đánh giá dataset với {len(dataset)} mục.")
        results = []

        for item in dataset:
            question = item.get("question", "")
            expected_rows = self._expected_rows(item)

            try:
                pipeline_res = self.pipeline.run(question, expected_rows=expected_rows)
            except Exception as e:
                logger.error(f"Pipeline lỗi với câu hỏi '{question}': {e}")
                pipeline_res = {
                    "cypher": "", "results": [], "is_valid": False,
                    "execution_success": False, "retries": 0, "latency": 0.0,
                }

            execution_success = pipeline_res["execution_success"]
            # Thực thi thất bại => không có đầu ra => P = R = F1 = 0
            if execution_success:
                prf = result_prf(pipeline_res["results"], expected_rows)
            else:
                prf = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

            results.append({
                "id": item.get("id"),
                "question": question,
                "generated_cypher": pipeline_res["cypher"],
                "is_valid": pipeline_res["is_valid"],
                "execution_success": execution_success,
                "precision": prf["precision"],
                "recall": prf["recall"],
                "f1": prf["f1"],
                "num_pred_rows": len(pipeline_res["results"]),
                "num_true_rows": len(expected_rows),
                "retries": pipeline_res["retries"],
                "latency": pipeline_res["latency"],
            })

        total = len(results)
        def avg(key: str) -> float:
            return sum(r[key] for r in results) / total if total > 0 else 0.0

        summary = {
            "total_queries": total,
            "precision": avg("precision"),
            "recall": avg("recall"),
            "f1_score": avg("f1"),
            "execution_accuracy": sum(1 for r in results if r["execution_success"]) / total if total > 0 else 0.0,
            "ontology_validity_rate": sum(1 for r in results if r["is_valid"]) / total if total > 0 else 0.0,
            "perfect_match_rate": sum(1 for r in results if r["f1"] == 1.0) / total if total > 0 else 0.0,
            "avg_latency": avg("latency"),
            "avg_retry_count": avg("retries"),
        }
        logger.info("Hoàn thành quá trình đánh giá dataset.")
        return {"summary": summary, "details": results}
