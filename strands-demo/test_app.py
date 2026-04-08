"""Tests for the beauty advisor agent tool logic."""

import json
from unittest.mock import MagicMock

import pytest

from app import (
    CUSTOMERS,
    WEATHER,
    lookup_customer,
    lookup_weather,
    query_knowledge_base,
)


# -----------------------------------------------------------------------
# lookup_customer
# -----------------------------------------------------------------------


class TestLookupCustomer:
    """Tests for the customer profile lookup."""

    def test_exact_match(self):
        result = json.loads(lookup_customer("alice"))
        assert result["name"] == "Alice Johnson"
        assert result["location"] == "Miami, Florida, US"

    def test_case_insensitive(self):
        result = json.loads(lookup_customer("Alice"))
        assert result["name"] == "Alice Johnson"

    def test_leading_trailing_whitespace(self):
        result = json.loads(lookup_customer("  maria  "))
        assert result["name"] == "María García"

    def test_not_found_lists_available(self):
        result = lookup_customer("unknown")
        assert "not found" in result.lower()
        for name in CUSTOMERS:
            assert name.title() in result

    @pytest.mark.parametrize("name", list(CUSTOMERS.keys()))
    def test_all_customers_return_valid_json(self, name):
        data = json.loads(lookup_customer(name))
        assert "name" in data
        assert "location" in data
        assert "skin_type" in data
        assert "preferences" in data


# -----------------------------------------------------------------------
# lookup_weather
# -----------------------------------------------------------------------


class TestLookupWeather:
    """Tests for the weather forecast lookup."""

    def test_exact_match(self):
        result = json.loads(lookup_weather("Miami, Florida, US"))
        assert result["month"] == "May 2026"
        assert result["avg_high_c"] == 31

    def test_case_insensitive(self):
        result = json.loads(lookup_weather("TOKYO, JAPAN"))
        assert result["avg_high_c"] == 24

    def test_partial_match_substring(self):
        result = json.loads(lookup_weather("Miami"))
        assert result["avg_high_c"] == 31

    def test_partial_match_city_only(self):
        result = json.loads(lookup_weather("barcelona"))
        assert result["avg_high_c"] == 22

    def test_not_found(self):
        result = lookup_weather("Atlantis")
        assert "No weather data available" in result

    @pytest.mark.parametrize("location", list(WEATHER.keys()))
    def test_all_locations_return_valid_json(self, location):
        data = json.loads(lookup_weather(location))
        assert "month" in data
        assert "summary" in data
        assert "uv_index" in data


# -----------------------------------------------------------------------
# query_knowledge_base
# -----------------------------------------------------------------------


class TestQueryKnowledgeBase:
    """Tests for the Bedrock Knowledge Base query wrapper."""

    def _make_mock_client(self, retrieval_results):
        client = MagicMock()
        client.retrieve.return_value = {"retrievalResults": retrieval_results}
        return client

    def test_returns_formatted_results(self):
        raw = [
            {
                "content": {"text": "Some product info"},
                "score": 0.95123,
                "location": {"s3Location": {"uri": "s3://bucket/file.md"}},
            }
        ]
        client = self._make_mock_client(raw)
        result = json.loads(query_knowledge_base("sunscreen", client, "KB123"))

        assert len(result) == 1
        assert result[0]["text"] == "Some product info"
        assert result[0]["score"] == 0.951
        assert result[0]["source"] == "s3://bucket/file.md"

    def test_calls_retrieve_with_correct_params(self):
        client = self._make_mock_client([])
        query_knowledge_base("discount policy", client, "TESTID")

        client.retrieve.assert_called_once_with(
            knowledgeBaseId="TESTID",
            retrievalQuery={"text": "discount policy"},
            retrievalConfiguration={
                "vectorSearchConfiguration": {"numberOfResults": 10}
            },
        )

    def test_empty_results(self):
        client = self._make_mock_client([])
        result = query_knowledge_base("nonexistent", client, "KB123")
        assert result == "No results found."

    def test_missing_optional_fields(self):
        raw = [{"content": {"text": "Partial data"}}]
        client = self._make_mock_client(raw)
        result = json.loads(query_knowledge_base("anything", client, "KB123"))

        assert result[0]["text"] == "Partial data"
        assert result[0]["score"] == 0
        assert result[0]["source"] == "unknown"

    def test_multiple_results(self):
        raw = [
            {
                "content": {"text": f"Result {i}"},
                "score": 0.9 - i * 0.1,
                "location": {"s3Location": {"uri": f"s3://b/file{i}.md"}},
            }
            for i in range(3)
        ]
        client = self._make_mock_client(raw)
        result = json.loads(query_knowledge_base("products", client, "KB123"))
        assert len(result) == 3
        assert result[0]["text"] == "Result 0"
        assert result[2]["text"] == "Result 2"
