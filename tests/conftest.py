import io

import pytest
from PIL import Image, ImageDraw

import app as app_module


@pytest.fixture(scope="session")
def client():
    app_module.app.config["TESTING"] = True
    app_module.limiter.enabled = False
    return app_module.app.test_client()


@pytest.fixture(scope="session")
def fundus_image():
    image = Image.new("RGB", (500, 500), (0, 0, 0))
    ImageDraw.Draw(image).ellipse((25, 25, 475, 475), fill=(165, 65, 30))
    return image


@pytest.fixture(scope="session")
def fundus_jpeg(fundus_image):
    buffer = io.BytesIO()
    fundus_image.save(buffer, "JPEG")
    return buffer.getvalue()
