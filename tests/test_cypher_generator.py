import pytest
from unittest.mock import patch, MagicMock
from src.generator.cypher_generator import CypherGenerator

def test_generate_cypher():
    generator = CypherGenerator(MagicMock())
    generator.chain = MagicMock()
    generator.chain.invoke.return_value = "MATCH (n) RETURN n"
    
    result = generator.generate("Find all nodes", "Node(User)")
    assert result == "MATCH (n) RETURN n"

def test_generate_cypher_clean_markdown():
    generator = CypherGenerator(MagicMock())
    generator.chain = MagicMock()
    generator.chain.invoke.return_value = "```cypher\nMATCH (n) RETURN n\n```"
    
    result = generator.generate("Find all nodes", "Node(User)")
    assert result == "MATCH (n) RETURN n"

def test_generate_cypher_error_handling():
    generator = CypherGenerator(MagicMock())
    generator.chain = MagicMock()
    generator.chain.invoke.side_effect = Exception("API Error")
    
    with pytest.raises(RuntimeError) as exc_info:
        generator.generate("Find all nodes", "Node(User)")
    assert "Lỗi khi sinh Cypher" in str(exc_info.value)
