"""Unit testler — ImageProcessingAgent"""

import torch
import pytest
from unittest.mock import patch, MagicMock
from agents.image_processing_agent import ImageProcessingAgent


@pytest.fixture
def agent():
    return ImageProcessingAgent()


def test_agent_name(agent):
    assert agent.name == "ImageProcessingAgent"


def test_preprocess_returns_correct_shape(agent, tmp_path):
    from PIL import Image
    img_path = tmp_path / "test.jpg"
    Image.new("RGB", (300, 300), color=(100, 150, 200)).save(img_path)

    tensor = agent.preprocess(str(img_path))

    assert tensor is not None
    assert tensor.shape == (1, 3, 224, 224)
    assert isinstance(tensor, torch.Tensor)


def test_preprocess_returns_none_on_bad_file(agent, tmp_path):
    bad_path = tmp_path / "corrupted.jpg"
    bad_path.write_bytes(b"not_an_image")

    result = agent.preprocess(str(bad_path))
    assert result is None


def test_run_skips_bad_images(agent):
    context = {
        "downloaded_images": {
            "Caretta caretta": ["/nonexistent/image.jpg"]
        }
    }
    with patch.object(agent, "preprocess", return_value=None):
        result = agent.run(context)

    assert result["processed_images"]["Caretta caretta"] == []
