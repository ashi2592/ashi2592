import pytest
import json
from unittest.mock import MagicMock, patch
from agentic_extraction import AgenticExtractionService, ExtractionStrategy, AgentState

@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    # Default behavior: return some chunks
    retriever.retrieve.return_value = [
        {"id": "chunk1", "text": "The company name is ACME Corp.", "page_num": 1},
        {"id": "chunk2", "text": "It was founded in 1990.", "page_num": 1}
    ]
    return retriever

@pytest.fixture
def mock_llm_service():
    llm_service = MagicMock()
    llm = MagicMock()
    llm_service._get_llm.return_value = llm

    # Default behavior for extraction
    llm_service.extract_single_field.return_value = {
        "value": "ACME Corp.",
        "confidence": 0.9,
        "references": ["chunk1"]
    }

    # Default behavior for failure analysis
    mock_response = MagicMock()
    mock_response.content = json.dumps({
        "failure_reason": "Not enough context",
        "refined_description": "Find the full official name of the company",
        "search_keywords": ["official name", "company"],
        "suggested_pages": [1],
        "strategy": "contextual"
    })
    llm.invoke.return_value = mock_response

    return llm_service

@pytest.fixture
def mock_neo4j_handler():
    return MagicMock()

@pytest.fixture
def service(mock_retriever, mock_llm_service, mock_neo4j_handler):
    return AgenticExtractionService(mock_retriever, mock_llm_service, mock_neo4j_handler)

def test_extract_field_agentic_success_first_try(service, mock_llm_service):
    field = {"name": "company_name", "type": "string", "description": "Name of the company"}
    all_chunks = [{"id": "chunk1", "text": "...", "page_num": 1}]

    result = service.extract_field_agentic(field, "doc1", "token1", all_chunks)

    assert result["value"] == "ACME Corp."
    assert result["confidence"] == 0.9
    mock_llm_service.extract_single_field.assert_called_once()

def test_extract_field_agentic_retry_success(service, mock_llm_service):
    field = {"name": "company_name", "type": "string", "description": "Name of the company"}
    all_chunks = [{"id": "chunk1", "text": "...", "page_num": 1}]

    # First call fails (low confidence), second call succeeds
    mock_llm_service.extract_single_field.side_effect = [
        {"value": "ACME", "confidence": 0.4, "references": ["chunk1"]},
        {"value": "ACME Corp.", "confidence": 0.9, "references": ["chunk1"]}
    ]

    result = service.extract_field_agentic(field, "doc1", "token1", all_chunks)

    assert result["value"] == "ACME Corp."
    assert result["confidence"] == 0.9
    assert mock_llm_service.extract_single_field.call_count == 2
    # Check if analysis was called
    mock_llm_service._get_llm().invoke.assert_called_once()

def test_extract_schema_agentic_parallel(service, mock_llm_service):
    schema_fields = [
        {"name": "field1", "type": "string"},
        {"name": "field2", "type": "string"}
    ]
    all_chunks = [{"id": "chunk1", "text": "...", "page_num": 1}]

    result = service.extract_schema_agentic(schema_fields, "doc1", "token1", all_chunks)

    assert "field1" in result
    assert "field2" in result
    assert result["field1"]["value"] == "ACME Corp."
    assert result["field2"]["value"] == "ACME Corp."
    assert mock_llm_service.extract_single_field.call_count == 2

def test_contextual_strategy_expansion(service, mock_retriever):
    field = {"name": "field1", "type": "string"}
    all_chunks = [
        {"id": "chunk0", "text": "zero"},
        {"id": "chunk1", "text": "one"},
        {"id": "chunk2", "text": "two"},
        {"id": "chunk3", "text": "three"}
    ]

    # Retriever returns chunk1
    mock_retriever.retrieve.return_value = [{"id": "chunk1", "text": "one"}]

    # Use private method to test strategy directly or call extract_field with mock setup
    # We'll mock llm_service to trigger contextual strategy via failure if we want,
    # or just test _get_comprehensive_chunks directly.

    chunks = service._get_comprehensive_chunks(
        "field1", "desc", "doc1", all_chunks, ExtractionStrategy.CONTEXTUAL
    )

    # Should contain chunk0, chunk1, chunk2 (neighbors of chunk1)
    chunk_ids = [c["id"] for c in chunks]
    assert "chunk0" in chunk_ids
    assert "chunk1" in chunk_ids
    assert "chunk2" in chunk_ids
    assert "chunk3" not in chunk_ids

def test_reference_truncation(service, mock_llm_service):
    field = {"name": "field1", "type": "string"}
    all_chunks = [{"id": f"chunk{i}", "text": "..."} for i in range(10)]

    mock_llm_service.extract_single_field.return_value = {
        "value": "val",
        "confidence": 0.9,
        "references": [f"chunk{i}" for i in range(10)]
    }

    result = service.extract_field_agentic(field, "doc1", "token1", all_chunks)

    assert len(result["references"]) == service.MAX_REFERENCES
    assert result["references"] == [f"chunk{i}" for i in range(5)]

def test_extract_field_agentic_uses_suggested_strategy(service, mock_llm_service):
    field = {"name": "field1", "type": "string"}
    all_chunks = [{"id": "chunk1", "text": "...", "page_num": 1}]

    # First attempt fails
    mock_llm_service.extract_single_field.side_effect = [
        {"value": None, "confidence": 0.0},
        {"value": "Success", "confidence": 0.9}
    ]

    # LLM suggests KEYWORD strategy
    mock_response = MagicMock()
    mock_response.content = json.dumps({
        "failure_reason": "Try keywords",
        "refined_description": "refined",
        "strategy": "keyword"
    })
    mock_llm_service._get_llm().invoke.return_value = mock_response

    with patch.object(service, '_extract_with_strategy', wraps=service._extract_with_strategy) as mock_extract:
        service.extract_field_agentic(field, "doc1", "token1", all_chunks)

        # Second call to _extract_with_strategy should use KEYWORD
        assert mock_extract.call_count == 2
        assert mock_extract.call_args_list[1].kwargs['strategy'] == ExtractionStrategy.KEYWORD
