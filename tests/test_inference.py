import threading

import numpy as np

import inference


def test_model_loads_with_safe_checkpoint_loading():
    model, _device, thresholds, metadata = inference.load_model()
    assert model is not None
    assert len(thresholds) == 4
    assert list(thresholds) == sorted(thresholds)
    assert metadata["best_qwk"] > 0


def test_pseudo_probabilities_are_consistent_with_predicted_class():
    _, _, thresholds, _ = inference.load_model()
    for score in np.arange(0.0, 4.0, 0.013):
        predicted_class, probs = inference.compute_pseudo_probabilities(float(score), thresholds)
        assert abs(probs.sum() - 1.0) < 1e-9
        assert int(np.argmax(probs)) == predicted_class


def test_classify_image_returns_expected_fields(fundus_image):
    result = inference.classify_image(fundus_image)
    assert 0 <= result["predicted_class"] <= 4
    assert len(result["probabilities"]) == 5
    assert result["processed_image"].startswith("data:image/png;base64,")


def test_gradcam_hooks_do_not_accumulate(fundus_image):
    model, *_ = inference.load_model()
    before = (len(model.conv_head._forward_hooks), len(model.conv_head._backward_hooks))
    for _ in range(3):
        inference.classify_image(fundus_image)
    after = (len(model.conv_head._forward_hooks), len(model.conv_head._backward_hooks))
    assert after == before


def test_concurrent_requests_give_identical_results(fundus_image):
    reference = inference.classify_image(fundus_image)["continuous_score"]
    scores, errors = [], []

    def worker():
        try:
            scores.append(inference.classify_image(fundus_image)["continuous_score"])
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert all(abs(score - reference) < 1e-4 for score in scores)


def test_uncertain_when_score_is_close_to_a_threshold():
    _, _, thresholds, _ = inference.load_model()
    for index, threshold in enumerate(thresholds):
        for offset in (-0.05, 0.0, 0.05):
            score = float(threshold) + offset
            _, probs = inference.compute_pseudo_probabilities(score, thresholds)
            result = inference.detect_uncertainty(list(probs), score, thresholds)
            assert result["is_uncertain"], (index, score)
            assert result["close_classes"] == [index, index + 1]
            assert inference.CLASS_NAMES[index] in result["message"]
            assert inference.CLASS_NAMES[index + 1] in result["message"]


def test_not_uncertain_far_from_every_threshold():
    _, _, thresholds, _ = inference.load_model()
    margin = inference.UNCERTAINTY_SCORE_MARGIN
    for score in np.arange(0.0, 4.0, 0.01):
        score = float(score)
        if np.min(np.abs(thresholds - score)) < margin + 1e-9:
            continue
        _, probs = inference.compute_pseudo_probabilities(score, thresholds)
        assert not inference.detect_uncertainty(list(probs), score, thresholds)["is_uncertain"], score


def test_abstention_fires_for_a_share_of_the_score_range_but_not_most_of_it():
    _, _, thresholds, _ = inference.load_model()
    scores = np.arange(0.0, 4.0, 0.01)
    flagged = sum(
        inference.detect_uncertainty(
            list(inference.compute_pseudo_probabilities(float(s), thresholds)[1]), float(s), thresholds
        )["is_uncertain"]
        for s in scores
    )
    assert 0 < flagged / len(scores) < 0.4


def test_classify_image_reports_uncertainty_when_score_sits_on_a_threshold(fundus_image, monkeypatch):
    _, _, thresholds, _ = inference.load_model()
    score = float(thresholds[1]) + 0.02
    predicted_class, probs = inference.compute_pseudo_probabilities(score, thresholds)
    real_run = inference.run_inference_with_gradcam

    def fake_run(*args, **kwargs):
        result = real_run(*args, **kwargs)
        result.update(predicted_class=predicted_class, probs=probs, continuous_score=score)
        return result

    monkeypatch.setattr(inference, "run_inference_with_gradcam", fake_run)
    result = inference.classify_image(fundus_image)
    assert result["is_uncertain"] is True
    assert result["close_classes"] == [1, 2]
    assert "Leve" in result["uncertainty_message"] and "Moderada" in result["uncertainty_message"]
