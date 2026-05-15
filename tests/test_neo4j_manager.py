import pytest
from unittest.mock import patch, MagicMock
from src.database.neo4j_manager import Neo4jManager

@patch("src.database.neo4j_manager.Neo4jGraph")
def test_neo4j_manager_get_schema(mock_neo4j_graph):
    # Mock Neo4jGraph instance
    mock_instance = MagicMock()
    mock_instance.schema = "Node properties are the following:"
    mock_neo4j_graph.return_value = mock_instance
    
    manager = Neo4jManager()
    schema = manager.get_schema()
    
    assert "Node properties" in schema
    mock_instance.refresh_schema.assert_called_once()

@patch("src.database.neo4j_manager.Neo4jGraph")
def test_neo4j_manager_execute_query(mock_neo4j_graph):
    # Mock Neo4jGraph instance
    mock_instance = MagicMock()
    mock_instance.query.return_value = [{"name": "Alice"}]
    mock_neo4j_graph.return_value = mock_instance
    
    manager = Neo4jManager()
    result = manager.execute_query("MATCH (n) RETURN n.name as name")
    
    assert result == [{"name": "Alice"}]
    mock_instance.query.assert_called_with("MATCH (n) RETURN n.name as name", params=None)
