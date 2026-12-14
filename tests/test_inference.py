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
