import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Chạy không cần GUI (phù hợp với môi trường server)
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any
from src.core.logger import get_logger

logger = get_logger(__name__)

class EvaluationReporter:
    """Công cụ tạo Evaluation Harness Artifacts: xuất CSV, JSON summary và Biểu đồ."""
    
    def __init__(self, log_dir: str = "logs", results_dir: str = "results") -> None:
        """
        Khởi tạo Reporter.
        
        Args:
            log_dir (str): Thư mục chứa các file log jsonl.
            results_dir (str): Thư mục xuất kết quả đánh giá (artifacts).
        """
        self.log_dir = Path(log_dir)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_full_report(self, log_filename: str, summary: Dict[str, Any]) -> None:
        """
        Tạo toàn bộ report: CSV chi tiết, JSON tổng hợp và Biểu đồ cột.
        
        Args:
            log_filename (str): Tên file log jsonl.
            summary (Dict[str, Any]): Dictionary chứa các metrics tổng hợp.
        """
        log_path = self.log_dir / log_filename
        if not log_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file log: {log_path}")
            
        # Đọc dữ liệu log
        data = []
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
                    
        df = pd.DataFrame(data)
        
        # 1. Xuất CSV (Chi tiết từng câu truy vấn)
        if "entities" in df.columns:
            df["entities"] = df["entities"].apply(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else x)
            
        csv_path = self.results_dir / f"{log_path.stem}_details.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"Đã xuất chi tiết CSV tại: {csv_path}")
        
        # 2. Xuất JSON (Tổng hợp chỉ số Summary)
        json_path = self.results_dir / f"{log_path.stem}_summary.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=4)
        logger.info(f"Đã xuất tổng hợp JSON tại: {json_path}")
        
        # 3. Vẽ và xuất Biểu đồ tổng hợp Metrics (PNG)
        self._generate_chart(summary, log_path.stem)
        
    def _generate_chart(self, summary: Dict[str, Any], base_name: str) -> None:
        """Hàm nội bộ vẽ biểu đồ cột từ summary dictionary."""
        try:
            metrics = {
                'Precision': summary.get('precision', 0) * 100,
                'Recall': summary.get('recall', 0) * 100,
                'F1-score': summary.get('f1_score', 0) * 100,
                'Execution Acc': summary.get('execution_accuracy', 0) * 100,
                'Ontology Valid': summary.get('ontology_validity_rate', 0) * 100
            }
            
            plt.figure(figsize=(10, 6))
            colors = ['#4CAF50', '#2196F3', '#FF5722', '#FFC107', '#9C27B0']
            bars = plt.bar(metrics.keys(), metrics.values(), color=colors)
            
            plt.ylim(0, 105)
            plt.title('Text2Cypher Evaluation Metrics (Harness)', fontsize=14, pad=15)
            plt.ylabel('Percentage (%)', fontsize=12)
            
            # Hiển thị số phần trăm trên cột
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
                
            chart_path = self.results_dir / f"{base_name}_chart.png"
            plt.savefig(chart_path, bbox_inches='tight', dpi=300)
            plt.close()
            logger.info(f"Đã xuất biểu đồ tổng hợp tại: {chart_path}")
        except Exception as e:
            logger.error(f"Lỗi khi vẽ biểu đồ Metrics: {e}")
