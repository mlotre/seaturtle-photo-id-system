"""Unit testler — ClassificationAgent"""

import pytest
import torch
from unittest.mock import MagicMock
from agents.classification_agent import ClassificationAgent


def make_mock_classifier(top_species="Caretta caretta", confidence=0.90):
    mock = MagicMock()
    scores = {s: 0.0 for s in [
        "Caretta caretta", "Chelonia mydas", "Testudo graeca",
        "Mauremys rivulata", "Trionyx triunguis",
    ]}
    scores[top_species] = confidence
    mock.predict.return_value = scores
    return mock


def make_mock_processor(tensor=None):
    mock = MagicMock()
    mock.preprocess.return_value = tensor or torch.zeros(1, 3, 224, 224)
    return mock


@pytest.fixture
def agent():
    return ClassificationAgent(
        classifier=make_mock_classifier(),
        processor=make_mock_processor(),
    )


def test_agent_name(agent):
    assert agent.name == "ClassificationAgent"


def test_run_adds_classification_results(agent, tmp_path):
    from PIL import Image
    img_path = tmp_path / "turtle.jpg"
    Image.new("RGB", (224, 224)).save(img_path)

    fake_tensor = torch.zeros(1, 3, 224, 224)
    context = {
        "processed_images": {
            "Caretta caretta": [{"path": str(img_path), "tensor": fake_tensor}]
        }
    }

    result = agent.run(context)

    assert "classification_results" in result
    assert len(result["classification_results"]) == 1
    item = result["classification_results"][0]
    assert item["predicted_species"] == "Caretta caretta"
    assert item["confidence"] == pytest.approx(0.90)


def test_low_confidence_flag_set_correctly():
    agent = ClassificationAgent(
        classifier=make_mock_classifier(confidence=0.40),
        processor=make_mock_processor(),
    )
    context = {
        "processed_images": {
            "Caretta caretta": [{"path": "/fake.jpg", "tensor": torch.zeros(1, 3, 224, 224)}]
        }
    }
    result = agent.run(context)
    assert result["classification_results"][0]["low_confidence"] is True


def test_classify_returns_empty_on_bad_image():
    bad_processor = MagicMock()
    bad_processor.preprocess.return_value = None  # açıkça None döndür
    agent = ClassificationAgent(
        classifier=make_mock_classifier(),
        processor=bad_processor,
    )
    scores = agent.classify("/nonexistent.jpg")
    assert scores == {}