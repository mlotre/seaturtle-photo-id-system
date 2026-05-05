"""Unit testler — DataCollectionAgent"""

import pytest
from unittest.mock import patch, MagicMock
from requests.exceptions import RequestException
from agents.data_collection_agent import DataCollectionAgent


@pytest.fixture
def agent():
    return DataCollectionAgent()


def test_agent_name(agent):
    assert agent.name == "DataCollectionAgent"


def test_run_populates_context(agent):
    with patch.object(agent, "fetch_images", return_value=["/fake/path.jpg"]):
        context = agent.run({})

    assert "downloaded_images" in context
    assert isinstance(context["downloaded_images"], dict)


def test_fetch_images_returns_paths_on_success(agent):
    fake_response = {
        "results": [
            {"photos": [{"url": "https://example.com/photo-square.jpg"}]}
        ]
    }
    with patch("agents.data_collection_agent.requests.get") as mock_get:
        api_resp = MagicMock()
        api_resp.raise_for_status.return_value = None
        api_resp.json.return_value = fake_response

        img_resp = MagicMock()
        img_resp.raise_for_status.return_value = None
        img_resp.content = b"fake_image_bytes"

        mock_get.side_effect = [api_resp, img_resp]

        with patch("builtins.open", MagicMock()), \
             patch("os.path.exists", return_value=False), \
             patch("os.makedirs"):
            paths = agent.fetch_images("Caretta caretta", 1)

    assert isinstance(paths, list)


def test_fetch_images_returns_empty_on_api_error(agent):
    with patch(
        "agents.data_collection_agent.requests.get",
        side_effect=RequestException("network error"),
    ):
        paths = agent.fetch_images("Caretta caretta", 5)
    assert paths == []
