import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
from src.core.logger import get_logger

logger = get_logger(__name__)

class PipelineLogger:
    """
    Lưu trữ lịch sử thực thi để phục vụ Evaluation (Exact Match, Google-BLEU, etc).
    Định dạng đầu ra là JSON Lines (jsonl).
    """
    
    def __init__(self, log_dir: str = "logs") -> None:
        """
        Khởi tạo PipelineLogger.
        
        Args:
            log_dir (str): Đường dẫn thư mục lưu log.
        """
        try:
            self.log_dir = Path(log_dir)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.current_log_file = self.log_dir / f"execution_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
            logger.info(f"Đã tạo file log mới tại: {self.current_log_file}")
        except Exception as e:
            logger.error(f"Không thể khởi tạo PipelineLogger: {e}")
            raise
        
    def log(self, record: Dict[str, Any]) -> None:
        """
        Ghi một record dạng JSON Lines.
        
        Args:
            record (Dict[str, Any]): Dữ liệu kết quả thực thi cần lưu.
        """
        try:
            record["timestamp"] = datetime.now().isoformat()
            with open(self.current_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"Lỗi khi ghi log JSONL: {e}")
