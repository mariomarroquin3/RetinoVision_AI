import io

from PIL import Image

import app as app_module


def post_file(client, payload: bytes, filename: str):
    return client.post(
        "/api/clasificar",
        data={"file": (io.BytesIO(payload), filename)},
        content_type="multipart/form-data",
    )


def test_pages_render(client):
    for path in ["/", "/clasificador", "/metricas", "/acerca", "/lugares-de-ayuda"]:
        assert client.get(path).status_code == 200


def test_classify_valid_image(client, fundus_jpeg):
    response = post_file(client, fundus_jpeg, "fundus.jpg")
    assert response.status_code == 200
    assert "predicted_class" in response.get_json()


def test_truncated_jpeg_returns_400_not_500(client, fundus_jpeg):
    response = post_file(client, fundus_jpeg[: len(fundus_jpeg) // 2], "broken.jpg")
    assert response.status_code == 400


def test_non_image_content_returns_400(client):
    assert post_file(client, b"not an image", "fake.jpg").status_code == 400


def test_disallowed_extension_returns_400(client, fundus_jpeg):
    assert post_file(client, fundus_jpeg, "fundus.gif").status_code == 400


def test_decompression_bomb_returns_400(client):
    buffer = io.BytesIO()
    Image.new("L", (20000, 20000)).save(buffer, "PNG")
    assert post_file(client, buffer.getvalue(), "bomb.png").status_code == 400


def test_health_does_not_leak_server_paths(client, monkeypatch):
    def boom():
        raise FileNotFoundError(r"C:\secret\server\path\model.pth")

    monkeypatch.setattr(app_module.inference, "load_model", boom)
    response = client.get("/api/salud")
    assert response.status_code == 503
    assert "secret" not in response.get_data(as_text=True)


VALID_PROBS = [{"class_index": i, "value": 0.2} for i in range(5)]


def test_explain_rejects_string_booleans(client):
    response = client.post(
        "/api/explicar",
        json={"predicted_class": 1, "confidence": 0.5, "probabilities": VALID_PROBS, "is_uncertain": "false"},
    )
    assert response.status_code == 400


def test_explain_rejects_out_of_range_class(client):
    response = client.post(
        "/api/explicar",
        json={"predicted_class": 9, "confidence": 0.5, "probabilities": VALID_PROBS, "is_uncertain": False},
    )
    assert response.status_code == 400


def test_report_feedback_is_stored(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "FEEDBACK_DIR", tmp_path)
    monkeypatch.setattr(app_module, "FEEDBACK_LOG", tmp_path / "reportes.jsonl")
    response = client.post(
        "/api/reportar",
        json={"predicted_class": 2, "confidence": 0.6, "is_uncertain": False, "comment": "x" * 900},
    )
    assert response.status_code == 200
    assert (tmp_path / "reportes.jsonl").exists()
