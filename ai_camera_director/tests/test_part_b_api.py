"""Part B module API ported from the notebook: detection results, weight uncertainty, explanations.

YOLO is replaced by a small fake so every detection outcome can be tested without ultralytics."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from part_b import model_api as api  # noqa: E402


class _Arr:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeYolo:
    """Returns fixed detections [(x1, y1, x2, y2, class_id, confidence)] in pixels of a 100x200 image."""
    names = {0: "person", 41: "cup", 60: "dining table"}

    def __init__(self, detections):
        self.detections = detections
        self.last_input = None

    def __call__(self, image, conf, verbose=False):
        self.last_input = image
        kept = [d for d in self.detections if d[5] >= conf]
        boxes = type("Boxes", (), {"xyxy": _Arr([d[:4] for d in kept]).values.reshape(-1, 4),
                                   "cls": _Arr([d[4] for d in kept]), "conf": _Arr([d[5] for d in kept])})()
        boxes.xyxy = _Arr(boxes.xyxy)
        return [type("Result", (), {"orig_shape": (200, 100), "boxes": boxes, "names": self.names})()]


@pytest.fixture
def yolo(monkeypatch):
    def install(detections):
        fake = FakeYolo(detections)
        monkeypatch.setattr(api, "_load_yolo", lambda: fake)
        return fake
    return install


BGR = np.zeros((200, 100, 3), np.uint8)


def test_detection_picks_the_dominant_person(yolo):
    yolo([(10, 20, 60, 180, 0, 0.9), (70, 100, 90, 140, 0, 0.8), (0, 0, 100, 50, 41, 0.95)])
    info = api.detect_subject_info(BGR)
    assert info["ok"] and info["failure_reason"] is None and info["label"] == "person"
    assert np.allclose(info["box"], [0.1, 0.1, 0.6, 0.9]) and info["n_subjects"] == 2
    assert 0 < info["runner_up_ratio"] < 1
    assert np.allclose(api.detect_subject(BGR), info["box"])


@pytest.mark.parametrize("detections,reason", [
    ([], "no_detection"),
    ([(0, 0, 100, 50, 41, 0.9), (0, 50, 100, 200, 60, 0.6)], "no_person"),
    ([(10, 20, 60, 180, 0, 0.15)], "low_confidence"),
])
def test_detection_failure_reasons(yolo, detections, reason):
    yolo(detections)
    info = api.detect_subject_info(BGR)
    assert not info["ok"] and info["box"] is None and info["failure_reason"] == reason
    if reason == "no_person":
        assert info["seen"] == ["cup", "dining table"]
    if reason == "low_confidence":
        assert info["confidence"] == pytest.approx(0.15) and info["candidate_box"] is not None


def test_unreadable_file_and_missing_detector(monkeypatch):
    assert api.detect_subject_info("does_not_exist.jpg")["failure_reason"] == "unreadable_image"
    monkeypatch.setattr(api, "_load_yolo", lambda: None)
    info = api.detect_subject_info(BGR)
    assert info["failure_reason"] == "detector_unavailable" and not info["ok"]
    with pytest.raises(api.NoSubjectError, match="detector_unavailable"):
        api.composition_features(np.zeros((64, 64, 3), np.uint8))


def test_yolo_loader_does_not_download_weights(monkeypatch,tmp_path):
    monkeypatch.setenv('DIRECTOR_YOLO_MODEL',str(tmp_path/'missing.pt'))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api,'_yolo',None)
    assert api._load_yolo() is None


def test_pil_images_reach_yolo_as_bgr(yolo):
    fake = yolo([(10, 20, 60, 180, 0, 0.9)])
    api.detect_subject_info(Image.new("RGB", (100, 200), (255, 0, 0)))  # pure red, RGB
    assert fake.last_input[0, 0].tolist() == [0, 0, 255]                 # red is last in BGR


def test_manual_box_wins_and_skips_detection(yolo):
    fake = yolo([(10, 20, 60, 180, 0, 0.9)])
    info = api.resolve_subject(BGR, box=[0.2, 0.1, 0.7, 0.9])
    assert info["ok"] and info["source"] == "manual" and fake.last_input is None
    assert api.resolve_subject(BGR)["source"] == "yolo"
    with pytest.raises(ValueError):
        api.resolve_subject(BGR, box=[0.7, 0.1, 0.2, 0.9])


def _choices(kind, n, seed, feature=0, reverse=False):
    names = api.FEATURE_NAMES[kind]
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(n, len(names))), rng.normal(size=(n, len(names)))
    labels = (a[:, feature] > b[:, feature]).astype(int)
    return a, b, (1 - labels) if reverse else labels


def test_weights_get_standard_errors():
    ranker = api.PreferenceRanker("color").fit(*_choices("color", 40, 1))
    assert ranker.w_se is not None and np.all(np.isfinite(ranker.w_se)) and np.all(ranker.w_se > 0)
    few = api.PreferenceRanker("color").fit(*_choices("color", 3, 1))
    assert few.w is None and few.w_se is None


def test_uncertainty_is_finite_for_extreme_scaled_differences():
    a,b,labels=_choices('color',40,8)
    a[:,0]=np.linspace(-1e200,1e200,40)
    b[:,0]=-a[:,0]
    with np.errstate(all='raise'):
        ranker=api.PreferenceRanker('color').fit(a,b,labels)
    assert np.all(np.isfinite(ranker.w_se)) and np.all(ranker.w_se>0)


def test_explanations_follow_the_choices():
    names = api.FEATURE_NAMES["color"]
    j = names.index("b_mean")
    likes = api.PreferenceRanker("color", prior="zero").fit(*_choices("color", 60, 2, feature=j))
    dislikes = api.PreferenceRanker("color", prior="zero").fit(*_choices("color", 60, 2, feature=j, reverse=True))
    assert "Prefers warmer color grades." in api.explain_preferences(likes)
    assert "Prefers cooler color grades." in api.explain_preferences(dislikes)
    assert len(api.explain_preferences(likes)) <= 3
    assert np.allclose(likes.w, -dislikes.w)  # prior="zero": reversing every choice flips the weights exactly


def test_too_few_choices_give_a_status_sentence():
    ranker = api.PreferenceRanker("composition").fit(*_choices("composition", 3, 1))
    assert api.explain_preferences(ranker) == ["Using the generic rule: 3 of 6 choices made so far."]
    assert api.explain_preferences(ranker, details=True) == []


def test_explanations_survive_save_and_load_and_old_files_still_load(tmp_path):
    ranker = api.PreferenceRanker("color").fit(*_choices("color", 40, 3))
    api.save_model(ranker, tmp_path / "m.json")
    loaded = api.load_model(tmp_path / "m.json")
    assert np.allclose(loaded.w_se, ranker.w_se)
    assert api.explain_preferences(loaded) == api.explain_preferences(ranker)
    old = json.loads((tmp_path / "m.json").read_text())
    del old["w_se"]  # a file saved by the app before this port
    (tmp_path / "old.json").write_text(json.dumps(old))
    legacy = api.load_model(tmp_path / "old.json")
    assert legacy.w_se is None and isinstance(api.explain_preferences(legacy), list)
    api.save_model(api.GenericRanker("color"), tmp_path / "generic.json")
    assert not api.load_model(tmp_path / "generic.json").is_personalized


def test_rank_candidates_orders_best_first():
    dark, mid, bright = (np.full((32, 32, 3), v, np.uint8) for v in (60, 120, 200))
    names = api.FEATURE_NAMES["color"]
    ranker = api.PreferenceRanker("color", prior="zero").fit(*_choices("color", 60, 4, feature=names.index("L_mean")))
    order, scores = api.rank_candidates(ranker, [dark, bright, mid])
    assert order[0] == 1 and order[-1] == 0 and len(scores) == 3
    with pytest.raises(ValueError):
        api.score_candidates(ranker, [dark], on_error="ignore")
