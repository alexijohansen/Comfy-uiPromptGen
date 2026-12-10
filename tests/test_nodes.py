"""Node-level tests with ComfyUI's output folder pointed at a temp dir."""

import pytest

from promptgen import NODE_CLASS_MAPPINGS, comfy
from promptgen.nodes.batch import PromptGenBatchImage, PromptGenBatchText
from promptgen.nodes.counter import PromptGenCounter
from promptgen.nodes.text import PromptGenShowText, PromptGenTemplate


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy, "output_dir", lambda: str(tmp_path))
    for module in ("promptgen.nodes.common", "promptgen.nodes.batch"):
        monkeypatch.setattr(f"{module}.output_dir", lambda: str(tmp_path))
    return tmp_path


def test_all_nodes_registered_with_stable_ids():
    assert set(NODE_CLASS_MAPPINGS) == {
        "PromptGenLineList", "PromptGenTemplate", "PromptGenOllamaRewrite", "PromptGenShowText",
        "PromptGenCounter", "PromptGenRandomFloat", "PromptGenBatchText", "PromptGenBatchImage", "PromptGenRandomImage",
        "PromptGenSaveSettings", "PromptGenBatchVideo", "PromptGenVR180Stereo", "PromptGenVR180",
        "PromptGenVR180Settings", "PromptGenSaveVR180", "PromptGenSaveVideoHQ",
        "PromptGenSaveVR180Image", "PromptGenVR180ToFlat", "PromptGenBatchVR180ToFlat",
        "PromptGenPairedFilenames", "PromptGenLoadTextFile", "PromptGenLoadImageFile",
        "PromptGenVideoList", "PromptGenJoinVideos",
        "PromptGenLoadSettings", "PromptGenGetSetting",
        "PromptGenCropForVideo", "PromptGenCompositeFrames",
        "PromptGenTrapeziumWarp", "PromptGenColorKey", "PromptGenCompositeImage", "PromptGenRefineMask",
    }


def test_template_node_accepts_any_numbered_input():
    optional = PromptGenTemplate.INPUT_TYPES()["optional"]
    assert "7" in optional and optional["7"][0] == "STRING"
    (prompt,) = PromptGenTemplate().run("a {1}", 0, **{"1": "cat"})
    assert prompt == "a cat"


def test_counter_and_save_node_together(out):
    counter, save = PromptGenCounter(), PromptGenShowText()
    saved = []
    for _ in range(3):
        name = counter.run("prompt", 4, 1, True, unique_id="9")["result"][1]
        saved.append(save.run("x", True, "promptgen/after/", name)["ui"]["saved_file"][0].replace("\\", "/"))
    assert saved == ["promptgen/after/prompt_0001.txt", "promptgen/after/prompt_0002.txt",
                     "promptgen/after/prompt_0003.txt"]


def test_counter_cache_key():
    assert PromptGenCounter.IS_CHANGED(auto_increment=True) != PromptGenCounter.IS_CHANGED(auto_increment=True)
    assert PromptGenCounter.IS_CHANGED(auto_increment=False) == ""


def test_save_off_reports_not_saved(out):
    assert PromptGenShowText().run("x", False, "p")["ui"]["saved_file"] == ["(not saved)"]


def test_batch_loader_walks_folder(out):
    folder = out / "prompts"
    folder.mkdir()
    for name, text in [("b.txt", "second"), ("a.txt", "first"), ("skip.png", "")]:
        (folder / name).write_text(text, encoding="utf-8")
    node = PromptGenBatchText()
    runs = [node.run("prompts", 0, True, "start over", unique_id="3")["result"] for _ in range(3)]
    assert runs == [("first", "a", 0, 2), ("second", "b", 1, 2), ("first", "a", 0, 2)]

    node2 = PromptGenBatchText()
    node2.run("prompts", 0, True, "stop", unique_id="4")
    node2.run("prompts", 0, True, "stop", unique_id="4")
    with pytest.raises(RuntimeError, match="are done"):
        node2.run("prompts", 0, True, "stop", unique_id="4")


def test_save_settings_writes_json(out):
    import json

    from promptgen.nodes.settings import PromptGenSaveSettings

    ui = PromptGenSaveSettings().run("before/", None, "ArtemyFantasy/prompt_0001", "a cat", "blurry",
                                     prompt={})["ui"]
    assert ui["saved_file"][0].replace("\\", "/") == "ArtemyFantasy/before/prompt_0001.json"
    data = json.loads((out / "ArtemyFantasy" / "before" / "prompt_0001.json").read_text(encoding="utf-8"))
    assert data["positive_prompt"] == "a cat" and data["negative_prompt"] == "blurry"


def test_save_settings_prompts_are_text_boxes_and_empty_is_null(out):
    import json

    from promptgen.nodes.settings import PromptGenSaveSettings

    spec = PromptGenSaveSettings.INPUT_TYPES()["optional"]["negative_prompt"]
    assert spec[0] == "STRING" and spec[1].get("multiline") and not spec[1].get("forceInput")
    PromptGenSaveSettings().run("", None, "s", "a cat", "", prompt={})
    data = json.loads((out / "s.json").read_text(encoding="utf-8"))
    assert data["positive_prompt"] == "a cat" and data["negative_prompt"] is None


def test_batch_image_loader_walks_folder(out, monkeypatch):
    from PIL import Image

    folder = out / "imgs"
    folder.mkdir()
    Image.new("RGB", (4, 2), (255, 0, 0)).save(folder / "a.png")
    Image.new("RGBA", (3, 3), (0, 0, 0, 0)).save(folder / "b.png")
    (folder / "notes.txt").write_text("not an image", encoding="utf-8")
    # torch is not needed to test the stepping: return the numpy arrays instead
    from promptgen.core.images import load_image_arrays
    monkeypatch.setattr(PromptGenBatchImage, "load", lambda self, path: load_image_arrays(path))

    node = PromptGenBatchImage()
    first = node.run("imgs", 0, True, "stop", unique_id="5")
    second = node.run("imgs", 0, True, "stop", unique_id="5")
    (rgb, mask, name, index, total) = first["result"]
    assert (name, index, total, rgb.shape, mask.max()) == ("a", 0, 2, (2, 4, 3), 0.0)
    assert second["result"][2:] == ("b", 1, 2) and second["result"][1].min() == 1.0  # fully transparent
    assert second["ui"]["next_number"] == [2]
    with pytest.raises(RuntimeError, match="are done"):
        node.run("imgs", 0, True, "stop", unique_id="5")


def test_batch_image_random_order_visits_each_once(out, monkeypatch):
    folder = out / "rand"
    folder.mkdir()
    names = [f"img_{i:02}" for i in range(8)]
    for n in names:
        (folder / f"{n}.png").write_bytes(b"")
    monkeypatch.setattr(PromptGenBatchImage, "load", lambda self, path: (None, None))
    assert "random_order" in PromptGenBatchImage.INPUT_TYPES()["required"]
    assert "random_order" not in PromptGenBatchText.INPUT_TYPES()["required"]

    node = PromptGenBatchImage()
    runs = [node.run("rand", 0, True, "stop", unique_id="r", random_order=True, random_seed=42)["result"]
            for _ in range(8)]
    seen = [r[2] for r in runs]
    assert sorted(seen) == names and seen != names       # every image once, not in name order
    assert [r[3] for r in runs] == list(range(8))        # index still counts up
    again = PromptGenBatchImage()
    assert [again.run("rand", i, False, "stop", random_order=True, random_seed=42)["result"][2]
            for i in range(8)] == seen                   # same seed, same order


def test_batch_image_queue_range_inputs(out, monkeypatch):
    folder = out / "range"
    folder.mkdir()
    for i in range(5):
        (folder / f"img_{i}.png").write_bytes(b"")
    monkeypatch.setattr(PromptGenBatchImage, "load", lambda self, path: (None, None))
    required = PromptGenBatchImage.INPUT_TYPES()["required"]
    assert list(required)[-2:] == ["queue_from", "queue_to"]  # last, so old workflows keep their values
    assert "queue_from" not in PromptGenBatchText.INPUT_TYPES()["required"]

    # The button queues each index with auto_increment off: every run loads exactly that image.
    node = PromptGenBatchImage()
    names = [node.run("range", i, False, "stop", queue_from=1, queue_to=3)["result"][2] for i in (1, 2, 3)]
    assert names == ["img_1", "img_2", "img_3"]
    # queue_from / queue_to don't change the cache key
    key = PromptGenBatchImage.IS_CHANGED(auto_increment=False, folder="range", index=2)
    assert PromptGenBatchImage.IS_CHANGED(auto_increment=False, folder="range", index=2,
                                          queue_from=0, queue_to=4) == key


def test_batch_image_empty_folder_is_a_clear_error(out):
    (out / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="No .png"):
        PromptGenBatchImage().run("empty", 0, True, "start over", random_order=True, random_seed=1)


def test_huge_text_file_is_refused(tmp_path, monkeypatch):
    from promptgen.core import textfiles

    path = tmp_path / "big.txt"
    path.write_text("x" * 100, encoding="utf-8")
    monkeypatch.setattr(textfiles, "MAX_TEXT_FILE_BYTES", 50)
    with pytest.raises(ValueError, match="too big"):
        textfiles.read_text_file(str(path))
    monkeypatch.setattr(textfiles, "MAX_TEXT_FILE_BYTES", 1000)
    assert textfiles.read_text_file(str(path)) == "x" * 100


def test_counter_queue_range_uses_stamped_numbers():
    counter = PromptGenCounter()
    inputs = PromptGenCounter.INPUT_TYPES()
    assert {"queue_from", "queue_to"} <= set(inputs["required"]) and "job" in inputs["optional"]
    # a range 5..7 queued while the field already showed 8: every run gets exactly its own number
    names = [counter.run("prompt", 4, 8, True, 5, 7, job=f'{{"number": {n}}}', unique_id="3")["result"]
             for n in (5, 6, 7)]
    assert names == [(5, "prompt_0005"), (6, "prompt_0006"), (7, "prompt_0007")]


def test_counter_two_ranges_back_to_back_stay_separate():
    counter = PromptGenCounter()
    # the button stamps each run, so a second range queued behind the first doesn't continue the first
    stamped = [1, 2, 3, 20, 21]
    got = [counter.run("p", 2, 99, True, job=f'{{"number": {n}}}', unique_id="1")["result"][0] for n in stamped]
    assert got == stamped


def test_counter_plain_run_after_range_starts_at_field():
    counter = PromptGenCounter()
    assert counter.run("p", 4, 13, True, unique_id="1")["result"][0] == 13     # counting: next would be 14
    for n in (5, 6, 7, 8, 9, 10, 11, 12):
        counter.run("p", 4, 13, True, job=f'{{"number": {n}}}', unique_id="1")
    # the button left the field at 13 (one after the range): a plain Run uses 13, not the old count's 14
    assert counter.run("p", 4, 13, True, unique_id="1")["result"][0] == 13
    assert counter.run("p", 4, 13, True, unique_id="1")["result"][0] == 14


def test_counter_range_run_ui_and_auto_increment_off():
    counter = PromptGenCounter()
    assert counter.run("p", 4, 1, True, job='{"number": 4}', unique_id="1")["ui"] == {"next_number": [5]}
    off = counter.run("p", 4, 1, False, job='{"number": 4}', unique_id="1")
    assert off["result"][0] == 4 and off["ui"] == {}
    # no job: unchanged behaviour
    assert counter.run("p", 4, 7, False, unique_id="1")["result"] == (7, "p_0007")


@pytest.mark.parametrize("job", ["nope", '{"n": 1}', '{"number": "x"}', '{"number": -1}', "[1]"])
def test_counter_rejects_bad_job(job):
    with pytest.raises(ValueError):
        PromptGenCounter().run("p", 4, 1, True, job=job, unique_id="1")


def test_counter_old_call_without_new_inputs_still_works():
    # older saved workflows have no queue_from / queue_to / job
    assert PromptGenCounter().run("prompt", 4, 1, True, unique_id="2")["result"] == (1, "prompt_0001")
