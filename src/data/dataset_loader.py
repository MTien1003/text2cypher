import ast
import json
from pathlib import Path
from typing import List, Dict, Any

class DatasetLoader:
    """
    Loads dataset for Text2Cypher evaluation.
    """
    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

    def load_json(self) -> List[Dict[str, Any]]:
        """
        Loads a JSON dataset containing questions and ground truth Cypher queries.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries representing the dataset records.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not valid JSON.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.file_path}")

        with open(self.file_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                return data
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON format in {self.file_path}: {e}")

    def load_python(self, var_name: str = "manual_samples", only_active: bool = True) -> List[Dict[str, Any]]:
        """
        Đọc dataset dạng file Python (vd: data/evaluation_samples.py chứa `manual_samples = [...]`)
        bằng ast.literal_eval (an toàn, không thực thi code).

        Mỗi record gồm: question, expected_cypher, nodes (kết quả chuẩn), active, ...

        Args:
            var_name (str): Tên biến chứa danh sách mẫu.
            only_active (bool): Chỉ lấy các mẫu có active == True.

        Raises:
            FileNotFoundError: Nếu file không tồn tại.
            ValueError: Nếu không tìm thấy biến hoặc file sai định dạng.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.file_path}")

        try:
            tree = ast.parse(self.file_path.read_text(encoding="utf-8"))
        except SyntaxError as e:
            raise ValueError(f"Invalid Python format in {self.file_path}: {e}")

        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == var_name for t in node.targets
            ):
                try:
                    data = ast.literal_eval(node.value)
                except ValueError as e:
                    raise ValueError(f"Biến '{var_name}' không phải literal hợp lệ: {e}")
                if only_active:
                    data = [d for d in data if d.get("active", True)]
                return data
        raise ValueError(f"Không tìm thấy biến '{var_name}' trong {self.file_path}")
