import time
from typing import Dict, Any, Callable, Optional

class AgenticPipeline:
    """
    Unified Pipeline Orchestrator điều phối toàn bộ quá trình 
    chuyển đổi Text sang Cypher và thực thi trên Neo4j.
    """
    def __init__(
        self, 
        neo4j_mgr, 
        generator, 
        ner, 
        schema_filter, 
        few_shot, 
        validator, 
        corrector, 
        pipeline_logger=None,
        entity_linker=None
    ):
        self.neo4j_mgr = neo4j_mgr
        self.generator = generator
        self.ner = ner
        self.schema_filter = schema_filter
        self.few_shot = few_shot
        self.validator = validator
        self.corrector = corrector
        self.pipeline_logger = pipeline_logger
        self.entity_linker = entity_linker

    def run(self, question: str, callbacks: Optional[Dict[str, Callable]] = None, expected_rows: Optional[list] = None) -> Dict[str, Any]:
        """
        Thực thi pipeline.
        
        Args:
            question (str): Câu hỏi ngôn ngữ tự nhiên.
            callbacks (Dict): Các hàm callback để cập nhật UI trực tiếp.
            expected_rows (Optional[list]): Kết quả chuẩn (ground truth) nếu có, để tính Precision/Recall/F1.
        """
        if callbacks is None:
            callbacks = {}
            
        start_time = time.time()
        
        # 1. Trích xuất NER & Entity Linking tới Neo4j
        entities = self.ner.extract(question)
        if "on_ner" in callbacks: callbacks["on_ner"](entities)

        matched_entities = ""
        if self.entity_linker and getattr(entities, "nodes", None):
            matched_entities = self.entity_linker.link_entities(entities.nodes)
            if "on_entity_link" in callbacks: callbacks["on_entity_link"](matched_entities)
        
        # 2. Lọc Schema (nếu schema đủ gọn <= 6000 ký tự thì giữ nguyên full schema để tránh cắt mất quan hệ)
        raw_schema = self.neo4j_mgr.get_schema()
        if isinstance(raw_schema, str) and len(raw_schema) <= 6000:
            filtered_schema = raw_schema
        else:
            filtered_schema = self.schema_filter.filter(question, entities, raw_schema)
        if "on_schema" in callbacks: callbacks["on_schema"](filtered_schema)
        
        # 3. Few-shot Retrieval
        few_shots = self.few_shot.get_similar_examples(question)
        if "on_few_shot" in callbacks: callbacks["on_few_shot"](few_shots)
        
        # 4. Sinh mã Cypher
        cypher = self.generator.generate(question, filtered_schema, few_shots, matched_entities=matched_entities)
        if "on_generate" in callbacks: callbacks["on_generate"](cypher)
        
        # 5. Kiểm định và Sửa lỗi (Validation & Self-Correction)
        is_valid, error_msg = self.validator.validate(cypher)
        retries = 0
        max_retries = 3
        final_cypher = cypher
        
        while not is_valid and retries < max_retries:
            if "on_correcting" in callbacks: callbacks["on_correcting"](error_msg, retries+1, max_retries)
            final_cypher = self.corrector.correct(question, filtered_schema, final_cypher, error_msg)
            if "on_corrected" in callbacks: callbacks["on_corrected"](final_cypher)
            
            is_valid, error_msg = self.validator.validate(final_cypher)
            retries += 1
            
        # 6. Thực thi truy vấn
        execution_success = False
        results = []
        if is_valid:
            try:
                results = self.neo4j_mgr.execute_query(final_cypher)
                execution_success = True
            except Exception as e:
                if "on_execute_error" in callbacks: callbacks["on_execute_error"](str(e))
                execution_success = False

        # 6b. Tự sửa lỗi khi truy vấn chạy được nhưng trả về 0 dòng (Empty-Result Self-Correction)
        if execution_success and len(results) == 0:
            empty_msg = (
                "Truy vấn Cypher chạy thành công nhưng trả về 0 dòng kết quả. "
                "Hãy kiểm tra lại tên thực thể (có thể khác chính tả/thứ tự từ trong Neo4j), nhãn node, "
                "hoặc loại quan hệ và viết lại câu truy vấn chính xác hơn."
            )
            if matched_entities:
                empty_msg += f"\n{matched_entities}"
            if "on_correcting" in callbacks:
                callbacks["on_correcting"](empty_msg, retries + 1, max_retries + 1)
            candidate_cypher = self.corrector.correct(question, filtered_schema, final_cypher, empty_msg)
            if candidate_cypher and candidate_cypher != final_cypher:
                cand_valid, _ = self.validator.validate(candidate_cypher)
                if cand_valid:
                    try:
                        cand_results = self.neo4j_mgr.execute_query(candidate_cypher)
                        if len(cand_results) > 0:
                            final_cypher = candidate_cypher
                            results = cand_results
                            retries += 1
                            if "on_corrected" in callbacks:
                                callbacks["on_corrected"](final_cypher)
                    except Exception:
                        pass
                
        latency = time.time() - start_time
        
        # 7. Lưu Log
        if self.pipeline_logger:
            log_data = {
                "question": question,
                "entities": entities.model_dump() if hasattr(entities, "model_dump") else {},
                "filtered_schema": filtered_schema,
                "generated_cypher": cypher,
                "corrected_cypher": final_cypher if cypher != final_cypher else None,
                "retries": retries,
                "is_valid": is_valid,
                "execution_success": execution_success,
                "latency": latency,
                "token_usage": 0,
                "cost": 0.0
            }
            log_data["num_pred_rows"] = len(results)
            if expected_rows is not None:
                try:
                    from src.evaluation.metrics import result_prf
                    prf = result_prf(results, expected_rows) if execution_success else \
                        {"precision": 0.0, "recall": 0.0, "f1": 0.0}
                    log_data["num_true_rows"] = len(expected_rows)
                    log_data.update(prf)
                except Exception:
                    pass
            self.pipeline_logger.log(log_data)
            
        return {
            "question": question,
            "cypher": final_cypher,
            "results": results,
            "is_valid": is_valid,
            "execution_success": execution_success,
            "latency": latency,
            "retries": retries,
            "entities": entities,
            "filtered_schema": filtered_schema,
            "few_shots": few_shots
        }
