import pytest
from unittest.mock import patch, MagicMock
from src.retrieval.ner import NERExtractor, Entities
from src.retrieval.schema_filter import SchemaFilter
from src.retrieval.few_shot import FewShotRetriever

def test_ner_extractor():
    extractor = NERExtractor(MagicMock())
    # Mocking extractor output
    extractor.extractor = MagicMock()
    extractor.extractor.invoke.return_value = Entities(nodes=["Metformin"], relationships=["INDICATION"])
    
    entities = extractor.extract("Metformin điều trị bệnh gì?")
    assert "metformin" in entities.nodes
    assert "indication" in entities.relationships

def test_schema_filter():
    filter_instance = SchemaFilter(MagicMock())
    filter_instance.chain = MagicMock()
    filter_instance.chain.invoke.return_value = "Node properties are the following:"
    
    entities = Entities(nodes=["User"], relationships=["KNOWS"])
    result = filter_instance.filter("Find all users", entities, "Full Schema")
    assert "Node properties" in result

@patch("src.retrieval.few_shot.GoogleGenerativeAIEmbeddings")
@patch("src.retrieval.few_shot.FAISS")
def test_few_shot_retriever(mock_faiss, mock_embeddings):
    examples = [{"question": "Find users", "cypher": "MATCH (u:User) RETURN u"}]
    
    # Khởi tạo retriever
    retriever = FewShotRetriever(examples)
    assert retriever.vectorstore is not None
    
    # Mocking similarity search
    mock_doc = MagicMock()
    mock_doc.page_content = "Find users"
    mock_doc.metadata = {"cypher": "MATCH (u:User) RETURN u"}
    retriever.vectorstore.similarity_search.return_value = [mock_doc]
    
    result = retriever.get_similar_examples("Users")
    assert "Ví dụ 1:" in result
    assert "MATCH (u:User) RETURN u" in result

def test_entity_linker():
    from src.retrieval.entity_linker import EntityLinker
    mock_neo4j = MagicMock()
    mock_neo4j.execute_query.return_value = [
        {"label": "disease", "name": "dermatitis, atopic", "score": 9.39}
    ]
    linker = EntityLinker(mock_neo4j)
    # Bỏ qua từ quá chung
    assert linker.link_entity("diseases") == []
    # Ánh xạ thực thể cụ thể
    hint = linker.link_entities(["atopic dermatitis"])
    assert "dermatitis, atopic" in hint
    assert ":disease" in hint
