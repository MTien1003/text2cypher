import time
from typing import List, Dict, Any
from src.database.neo4j_manager import Neo4jManager
from src.core.pipeline import AgenticPipeline
from src.evaluation.metrics import exact_match, google_bleu
from src.evaluation.logger import PipelineLogger
from src.core.logger import get_logger

logger = get_logger(__name__)

class Evaluator:
    """Điều phối Đánh giá các Metrics trên một Dataset thông qua Unified Pipeline."""
    
    def __init__(
        self,
        pipeline: AgenticPipeline,
        neo4j_mgr: Neo4jManager,
        pipeline_logger: PipelineLogger
    ) -> None:
        self.pipeline = pipeline
        self.neo4j_mgr = neo4j_mgr
        self.pipeline_logger = pipeline_logger

    def evaluate_dataset(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Đánh giá bộ dataset thông qua toàn bộ pipeline.
        
        Args:
            dataset (List[Dict[str, Any]]): Danh sách câu hỏi và ground truth cypher.
            
        Returns:
            Dict[str, Any]: Tổng kết đánh giá (summary) và chi tiết (details).
        """
        logger.info(f"Bắt đầu đánh giá dataset với {len(dataset)} mục.")
        results = []

        for item in dataset:
            question = item.get("question", "")
            target_cypher = item.get("cypher", "")
            start_time = time.time()
            
            # Chạy Unified Pipeline
            pipeline_res = self.pipeline.run(question)
            
            final_cypher = pipeline_res["cypher"]
            is_valid = pipeline_res["is_valid"]
            execution_success = pipeline_res["execution_success"]
            retries = pipeline_res["retries"]
            pred_data = pipeline_res["results"]
            
            # Execute Semantic Match (Đánh giá độ chính xác dữ liệu thực tế)
            data_match = False
            if is_valid and execution_success:
                try:
                    true_data = self.neo4j_mgr.execute_query(target_cypher)
                    # So sánh kết quả trả về của 2 truy vấn
                    pred_set = {str(sorted(d.items())) for d in pred_data}
                    true_set = {str(sorted(d.items())) for d in true_data}
                    if pred_set == true_set:
                        data_match = True
                except Exception as e:
                    logger.warning(f"Lỗi khi chạy target_cypher: {e}")
                    
            latency = time.time() - start_time
            
            # Tính Metrics văn bản
            em = exact_match(final_cypher, target_cypher)
            gleu = google_bleu(final_cypher, target_cypher)
            
            # Lưu vết
            log_entry = {
                "question": question,
                "target_cypher": target_cypher,
                "generated_cypher": final_cypher,
                "is_valid": is_valid,
                "execution_success": execution_success,
                "exact_match": em,
                "google_bleu": gleu,
                "data_match": data_match,
                "retries": retries,
                "latency": latency,
                "token_usage": 0,
                "cost": 0.0
            }
            results.append(log_entry)
            self.pipeline_logger.log(log_entry)
            
        # Tổng hợp
        total = len(results)
        summary = {
            "total_queries": total,
            "exact_match_rate": sum(1 for r in results if r["exact_match"]) / total if total > 0 else 0.0,
            "avg_google_bleu": sum(r["google_bleu"] for r in results) / total if total > 0 else 0.0,
            "execution_accuracy": sum(1 for r in results if r["execution_success"]) / total if total > 0 else 0.0,
            "ontology_validity_rate": sum(1 for r in results if r["is_valid"]) / total if total > 0 else 0.0,
            "semantic_match_rate": sum(1 for r in results if r["data_match"]) / total if total > 0 else 0.0,
            "avg_latency": sum(r["latency"] for r in results) / total if total > 0 else 0.0,
            "avg_retry_count": sum(r["retries"] for r in results) / total if total > 0 else 0.0,
        }
        logger.info("Hoàn thành quá trình đánh giá dataset.")
        return {"summary": summary, "details": results}
