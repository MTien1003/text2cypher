import pytest
from unittest.mock import patch, MagicMock
from src.validation.validator import CypherValidator
from src.validation.self_correction import SelfCorrector

def test_cypher_validator():
    mock_neo4j = MagicMock()
    validator = CypherValidator(mock_neo4j)
    
    # Test valid
    mock_neo4j.execute_query.return_value = []
    is_valid, msg = validator.validate("MATCH (n) RETURN n")
    assert is_valid == True
    
    # Test exception
    mock_neo4j.execute_query.side_effect = Exception("SyntaxError")
    is_valid, msg = validator.validate("MATCH n RETURN n")
    assert is_valid == False
    assert "SyntaxError" in msg

def test_self_corrector():
    corrector = SelfCorrector(MagicMock())
    corrector.chain = MagicMock()
    corrector.chain.invoke.return_value = "```cypher\nMATCH (n) RETURN n\n```"
    
    result = corrector.correct("Tìm tất cả node", "Node {}", "MATCH n RETURN n", "Syntax error")
    assert result == "MATCH (n) RETURN n"
