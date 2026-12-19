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

def test_cypher_validator_ontology_and_unbounded():
    mock_neo4j = MagicMock()
    mock_neo4j.get_schema.return_value = "(:drug)-[:indication]->(:disease)\n(:drug)-[:target]->(:gene_or_protein)\n(:drug)-[:is_a]->(:category)"
    mock_neo4j.execute_query.return_value = []
    validator = CypherValidator(mock_neo4j)

    ok, _ = validator.validate("MATCH (d:drug)-[:indication]->(dis:disease) RETURN dis.name")
    assert ok is True

    # Quan hệ bịa phải bị chặn
    ok, msg = validator.validate("MATCH (d:drug)-[:used_to_treat]->(dis:disease) RETURN dis.name")
    assert ok is False and "used_to_treat" in msg

    # Nhãn node bịa phải bị chặn
    ok, msg = validator.validate("MATCH (d:medicine)-[:indication]->(dis:disease) RETURN dis.name")
    assert ok is False and "medicine" in msg

    # Đường đi không giới hạn [*] phải bị chặn
    ok, msg = validator.validate("MATCH (d:drug)-[*]-(dis:disease) RETURN dis.name")
    assert ok is False and "[*]" in msg

    # Viết hoa cứng trong {name: '...'} phải bị chặn (trừ :category)
    ok, msg = validator.validate("MATCH (d:drug {name: 'Lenvatinib'})-[:indication]->(dis:disease) RETURN dis.name")
    assert ok is False and "toLower" in msg

    ok, _ = validator.validate("MATCH (c:category {name: 'Micronutrients'}) RETURN c.name")
    assert ok is True
