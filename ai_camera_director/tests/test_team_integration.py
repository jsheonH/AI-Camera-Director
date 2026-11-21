import csv
import json
from io import StringIO

import numpy as np
from PIL import Image

from adapters.part_a_adapter import MAX_ADDED_CLIP, PartACandidateAdapter
from baselines import clip_stats
from adapters.part_b_adapter import PartBRankingAdapter
from demo_data import scene, seed_demo
from part_a_import import import_part_a_session, part_a_response_csv
from part_b.model_api import FEATURE_NAMES, PreferenceRanker, load_model, save_model
from services.preference_service import ordered_pair
from storage import Storage


def test_part_b_model_round_trip(tmp_path):
    rng = np.random.default_rng(5810)
    a = rng.normal(size=(8, len(FEATURE_NAMES["color"])))
    b = rng.normal(size=a.shape)
    labels = (a[:, 0] > b[:, 0]).astype(int)
    ranker = PreferenceRanker("color").fit(a, b, labels)
    assert ranker.is_personalized
    path = tmp_path / "ranker.json"
    save_model(ranker, path)
    reopened = load_model(path)
    assert reopened.feature_names == FEATURE_NAMES["color"]
    assert np.allclose(reopened.score(a), ranker.score(a))


def test_part_a_generators_feed_part_b(tmp_path):
    image, box = scene(3)
    adapter = PartACandidateAdapter()
    crops = adapter.composition(image, "scene", box, tmp_path / "crops")
    colors = adapter.color(image, "scene", tmp_path / "colors")
    assert len(crops) >= 2
    # neutral + 22 single-setting grades, minus any that clip (the bright sky drops exposure +2)
    assert 2 <= len(colors) <= 23 and any(item.params["name"] == "neutral" for item in colors)
    assert all(item.params["clip_added"] <= MAX_ADDED_CLIP for item in colors)
    assert all(item.params["generator_version"].startswith("part-a-") for item in crops + colors)
    store = Storage(tmp_path / "store")
    seed_demo(store)
    for task in ("composition", "color"):
        for pair in store.pairs(task, "train")[:6]:
            left, right = ordered_pair("joseph", pair)
            store.record_choice("joseph", pair, left, right, left, rt_ms=123)
        model = PartBRankingAdapter(store).train_model("joseph", task)
        assert model["is_personalized"]
        pool = crops if task == "composition" else colors
        assert len(PartBRankingAdapter(store).score_candidates(model, pool)) == len(pool)


def test_part_a_color_candidates_skip_clipping_edits(tmp_path):
    # A bright photo: +0.7 EV would blow out most of it, so it must not become a candidate.
    image = Image.new("RGB", (120, 90), (225, 225, 220))
    colors = PartACandidateAdapter().color(image, "bright", tmp_path / "colors")
    names = {item.params["name"] for item in colors}
    assert "neutral" in names and "exposure_+2" not in names
    assert all(item.params["clip_added"] <= MAX_ADDED_CLIP for item in colors)


def test_part_a_color_candidates_skip_crushed_shadows(tmp_path):
    # A dark photo: stronger contrast crushes the shadows to pure black without pushing any value
    # past the color range, which the old filter (apply_grade's clip_added) did not count.
    ramp = np.linspace(6, 120, 120, dtype=np.float32)
    dark = np.repeat(np.repeat(ramp[None, :, None], 90, 0), 3, 2).astype(np.uint8)
    colors = PartACandidateAdapter().color(Image.fromarray(dark), "dark", tmp_path / "colors")
    names = {item.params["name"] for item in colors}
    assert "neutral" in names and "contrast_+2" not in names
    for item in colors:
        stats = clip_stats(dark, np.asarray(Image.open(item.image_path).convert("RGB")))
        assert stats["new_shadow_clip"] + stats["new_highlight_clip"] <= MAX_ADDED_CLIP


def test_part_a_session_import_and_response_export(tmp_path):
    repo = tmp_path / "repo"
    (repo / "data" / "render").mkdir(parents=True)
    (repo / "sessions_pilot").mkdir()
    image_a = repo / "data" / "render" / "a.jpg"
    image_b = repo / "data" / "render" / "b.jpg"
    Image.new("RGB", (100, 80), "red").save(image_a)
    Image.new("RGB", (100, 80), "blue").save(image_b)
    record = {
        "pair_id": "composition:test:zoom:1",
        "photo_id": "test",
        "task": "composition",
        "split": "train",
        "a": {"image": "render/a.jpg", "subject_box_in_crop": [0.2, 0.1, 0.7, 0.9]},
        "b": {"image": "render/b.jpg", "subject_box_in_crop": [0.1, 0.1, 0.6, 0.9]},
    }
    (repo / "data" / "pairs_composition.jsonl").write_text(json.dumps(record) + "\n")
    (repo / "data" / "pairs_color.jsonl").write_text("")
    session = {"blocks": [{"trials": [{"pair_id": record["pair_id"]}]}]}
    (repo / "sessions_pilot" / "p01.json").write_text(json.dumps(session))
    store = Storage(tmp_path / "storage")
    status = import_part_a_session(store, repo)
    assert status["status"] == "imported" and status["pairs"] == 1
    pair = store.pairs()[0]
    store.record_choice("user", pair, pair.candidate_b, pair.candidate_a, pair.candidate_a, rt_ms=456)
    rows = list(csv.DictReader(StringIO(part_a_response_csv(store, "user"))))
    assert rows[0]["shown_left"] == "b"
    assert rows[0]["choice"] == "a"
    assert rows[0]["rt_ms"] == "456"
