import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from src.api.main import app

client = TestClient(app)

@patch("src.api.main.get_pipeline")
def test_generate_and_execute_api_success(mock_get_pipeline):
    # Mock Pipeline
    mock_pipeline = mock_get_pipeline.return_value
    mock_pipeline.run.return_value = {
        "cypher": "MATCH (n) RETURN n",
        "results": [{"name": "Alice"}],
        "is_valid": True
    }
    
    response = client.post(
        "/api/v1/generate_and_execute",
        json={"question": "Find all"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["cypher"] == "MATCH (n) RETURN n"
    assert data["results"] == [{"name": "Alice"}]

@patch("src.api.main.get_pipeline")
def test_generate_and_execute_api_invalid_cypher(mock_get_pipeline):
    # Mock Pipeline
    mock_pipeline = mock_get_pipeline.return_value
    mock_pipeline.run.return_value = {
        "cypher": "MATCH n",
        "results": [],
        "is_valid": False
    }
    
    response = client.post(
        "/api/v1/generate_and_execute",
        json={"question": "Find all"}
    )
    
    assert response.status_code == 400
    assert "Could not generate valid Cypher" in response.json()["detail"]

@patch("src.api.main.get_pipeline")
def test_generate_and_execute_api_error(mock_get_pipeline):
    # Mock Pipeline to raise error
    mock_pipeline = mock_get_pipeline.return_value
    mock_pipeline.run.side_effect = Exception("DB Connection Failed")
    
    response = client.post(
        "/api/v1/generate_and_execute",
        json={"question": "Find all"}
    )
    
    assert response.status_code == 500
    assert "DB Connection Failed" in response.json()["detail"]
