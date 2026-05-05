"""Unit testler — ReportingAgent"""

import os
import pytest
from unittest.mock import patch, MagicMock
from agents.reporting_agent import ReportingAgent


@pytest.fixture
def agent():
    return ReportingAgent()


def test_agent_name(agent):
    assert agent.name == "ReportingAgent"


def test_run_creates_card_paths(agent, tmp_path):
    with patch("agents.reporting_agent.Config.REPORTS_DIR", str(tmp_path)):
        context = {
            "classification_results": [
                {
                    "image_path": "",
                    "true_species": "Caretta caretta",
                    "predicted_species": "Caretta caretta",
                    "confidence": 0.92,
                    "all_scores": {"Caretta caretta": 0.92},
                    "low_confidence": False,
                }
            ]
        }
        result = agent.run(context)

    assert "identity_card_paths" in result
    assert len(result["identity_card_paths"]) == 1
    assert result["identity_card_paths"][0].endswith(".pdf")


def test_run_with_empty_results(agent):
    context = {"classification_results": []}
    result = agent.run(context)
    assert result["identity_card_paths"] == []
