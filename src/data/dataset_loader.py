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
