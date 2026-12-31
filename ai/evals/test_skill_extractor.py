"""Offline checks for AI-24."""

from unittest.mock import Mock

import pytest

from ai.extraction.skill_extractor import extract_skills
from ai.gemini_client import GeminiClient


@pytest.mark.parametrize("text, expected", [
    ("Python3, REACT.js, Fast API, machine learning, ML, python, ReactJS",
     ["Python", "React", "FastAPI", "ML"]),
    ("JavaScript and NoSQL, HTML, reactivate, Flaskier", ["JavaScript", "HTML"]),
    ("C++17/C# and .NET, Java + SpringBoot", ["C++", "C#", ".NET", "Java", "Spring Boot"]),
    ("React Native; React; NodeJS; node.js; K8s", ["React Native", "React", "Node.js", "Kubernetes"]),
    ("Data analytics, data analysis and project management", ["Data Analysis", "Project Management"]),
])
def test_keywords(text, expected):
    assert extract_skills(text) == expected


def test_fallback_is_optional():
    client = Mock(spec=GeminiClient)
    assert extract_skills("Elixir", client=client) == []
    assert extract_skills("Elixir", use_ai=True) == []
    assert extract_skills("  ", True, client) == []
    assert extract_skills("postgres, PostgreSQL", True, client) == ["PostgreSQL"]
    client.generate.assert_not_called()


def test_fallback_filters_and_orders_skills():
    client = Mock(spec=GeminiClient)
    client.generate.return_value = ({"skills": ["Kotlin", "elixir", "Elixir", "Go", None, "Scala"]}, {})
    assert extract_skills("Elixir and Kotlin in Gotham", True, client) == ["Elixir", "Kotlin"]
    client.generate.assert_called_once()


@pytest.mark.parametrize("response", [None, ([], {}), ({"skills": "Elixir"}, {}), ({}, {})])
def test_invalid_response(response):
    client = Mock(spec=GeminiClient)
    client.generate.return_value = response
    assert extract_skills("Elixir", True, client) == []


def test_provider_error():
    client = Mock(spec=GeminiClient)
    client.generate.side_effect = TimeoutError()
    assert extract_skills("Elixir", True, client) == []
