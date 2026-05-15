import pytest
import json
from pathlib import Path
from src.data.dataset_loader import DatasetLoader

@pytest.fixture
def sample_dataset_path(tmp_path):
    data = [
        {"question": "Find all users", "cypher": "MATCH (u:User) RETURN u"}
    ]
    file_path = tmp_path / "test_dataset.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return file_path

def test_load_json_success(sample_dataset_path):
    loader = DatasetLoader(sample_dataset_path)
    data = loader.load_json()
    assert len(data) == 1
    assert data[0]["question"] == "Find all users"

def test_load_json_file_not_found():
    loader = DatasetLoader("non_existent_file.json")
    with pytest.raises(FileNotFoundError):
        loader.load_json()

def test_load_json_invalid_format(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("invalid json content")
    loader = DatasetLoader(file_path)
    with pytest.raises(ValueError):
        loader.load_json()
