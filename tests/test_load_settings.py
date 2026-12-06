"""Load Settings and Get Setting: reading files written by Save Settings back into typed outputs."""

import json

import pytest

from promptgen import NODE_CLASS_MAPPINGS, comfy
from promptgen.core.settings import (LOAD_DEFAULTS, collect_settings, get_value, loaded_values, parse_settings,
                                     settings_json, to_number)
from promptgen.nodes.settings import PromptGenGetSetting, PromptGenLoadSettings

from test_settings import PROMPT

NAMES = PromptGenLoadSettings.RETURN_NAMES


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy, "output_dir", lambda: str(tmp_path))
    for module in ("promptgen.nodes.common", "promptgen.nodes.batch", "promptgen.nodes.settings"):
        monkeypatch.setattr(f"{module}.output_dir", lambda: str(tmp_path))
    return tmp_path


def _write(folder, name, settings):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(settings_json(settings), encoding="utf-8")


def _outputs(result):
    return dict(zip(NAMES, result["result"]))


def test_round_trip_from_save_settings():
    saved = parse_settings(settings_json(collect_settings(PROMPT, positive="a cat", negative="blurry")))
    values, defaulted = loaded_values(saved)
    assert values == {"positive_prompt": "a cat", "negative_prompt": "blurry", "model": "sdxl.safetensors",
                      "seed": 123456, "steps": 30, "cfg": 6.5, "sampler_name": "euler", "scheduler": "normal",
                      "denoise": 1.0, "width": 832, "height": 1216}
    assert defaulted == []
    assert isinstance(values["cfg"], float) and isinstance(values["steps"], int)


def test_empty_settings_use_defaults_and_say_so():
    values, defaulted = loaded_values(collect_settings({}))
    assert values == LOAD_DEFAULTS
    assert defaulted == ["seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "width", "height"]


def test_advanced_sampler_noise_seed_and_sampler_index():
    data = {"samplers": [
        {"type": "KSamplerAdvanced", "noise_seed": 7, "steps": 10, "cfg": 5, "sampler_name": "dpmpp_2m",
         "scheduler": "karras"},
        {"type": "KSampler", "seed": "(from Foo node 9)", "steps": 4, "cfg": 2.0, "denoise": 0.4,
         "sampler_name": "euler", "scheduler": "simple"},
    ]}
    first, _ = loaded_values(data, 0)
    assert (first["seed"], first["cfg"], first["sampler_name"]) == (7, 5.0, "dpmpp_2m")
    second, defaulted = loaded_values(data, 1)
    assert (second["seed"], second["steps"], second["denoise"]) == (0, 4, 0.4)
    assert defaulted == ["seed", "width", "height"]  # an unresolved link isn't a number
    with pytest.raises(ValueError, match="2 sampler"):
        loaded_values(data, 2)


def test_parse_settings_rejects_non_objects():
    with pytest.raises(ValueError, match="Not valid JSON"):
        parse_settings("{oops")
    with pytest.raises(ValueError, match="not an object"):
        parse_settings("[1, 2]")


def test_get_value_paths():
    data = {"samplers": [{"cfg": 6.5}, {"cfg": 3}], "resolution": {"width": 832}, "loras": []}
    assert get_value(data, "samplers.0.cfg") == 6.5
    assert get_value(data, "samplers.-1.cfg") == 3
    assert get_value(data, " resolution . width ") == 832
    assert get_value(data, "loras.0.name", "none") == "none"
    assert get_value(data, "samplers.5", "x") == "x"
    assert get_value(data, "") is data


def test_to_number():
    assert to_number("6.5", float) == 6.5 and to_number(6.6, int) == 7 and to_number(True, int) == 1
    assert to_number(None, int) is None and to_number("(from X node 1)", float) is None
    assert to_number(float("nan"), float) is None


def test_load_settings_walks_folder_and_queue_kind(out):
    folder = out / "promptgen" / "settings"
    _write(folder, "b.json", {"positive_prompt": "second", "samplers": [{"seed": 2, "cfg": 7}]})
    _write(folder, "a.json", collect_settings(PROMPT, (1, 768, 512, 3), positive="first"))
    (folder / "a.txt").write_text("not settings", encoding="utf-8")
    node = PromptGenLoadSettings()
    runs = [node.run("promptgen/settings", 0, True, "start over", unique_id="1") for _ in range(3)]
    first, second, third = (_outputs(r) for r in runs)
    assert (first["positive_prompt"], first["width"], first["height"], first["name"], first["total"]) == \
        ("first", 512, 768, "a", 2)
    assert json.loads(first["json"])["positive_prompt"] == "first"
    assert (second["positive_prompt"], second["seed"], second["cfg"], second["index"]) == ("second", 2, 7.0, 1)
    assert runs[1]["ui"]["loaded"][0] == "2/2: b.json"
    assert "used defaults: steps" in runs[1]["ui"]["loaded"][1]
    assert third["name"] == "a"
    assert PromptGenLoadSettings.KIND == "settings"


def test_load_settings_by_filename(out):
    folder = out / "runs"
    _write(folder, "prompt_0001.json", {"positive_prompt": "one"})
    _write(folder, "prompt_0002.json", {"positive_prompt": "two", "samplers": [{"seed": 5}]})
    result = PromptGenLoadSettings().run("runs", 0, False, "stop", filename="prompt_0002")
    o = _outputs(result)
    assert (o["positive_prompt"], o["seed"], o["name"], o["index"], o["total"]) == ("two", 5, "prompt_0002", 1, 2)
    full = str(folder / "prompt_0001.json")
    assert _outputs(PromptGenLoadSettings().run("elsewhere", 0, False, "stop", filename=full))["positive_prompt"] \
        == "one"
    with pytest.raises(FileNotFoundError):
        PromptGenLoadSettings().run("runs", 0, False, "stop", filename="prompt_0003")


def test_load_settings_cache_key_follows_named_file(out):
    folder = out / "runs"
    _write(folder, "s.json", {"positive_prompt": "one"})
    before = PromptGenLoadSettings.IS_CHANGED(auto_increment=False, folder="runs", filename="s", index=0)
    import os
    os.utime(folder / "s.json", (1, 1))
    assert PromptGenLoadSettings.IS_CHANGED(auto_increment=False, folder="runs", filename="s", index=0) != before


def test_load_settings_bad_file_names_the_path(out):
    folder = out / "bad"
    folder.mkdir()
    (folder / "x.json").write_text("{not json", encoding="utf-8")
    from promptgen.nodes.batch import NoLoadableFileError
    with pytest.raises(NoLoadableFileError, match="x.json.*Not valid JSON"):
        PromptGenLoadSettings().run("bad", 0, True, "stop", unique_id="b")
    # With a good file after it, the bad one is skipped instead.
    _write(folder, "y.json", {"positive_prompt": "ok"})
    o = _outputs(PromptGenLoadSettings().run("bad", 0, True, "stop", unique_id="c"))
    assert (o["positive_prompt"], o["name"], o["index"]) == ("ok", "y", 1)


def test_load_settings_outputs_are_typed():
    types = dict(zip(NAMES, PromptGenLoadSettings.RETURN_TYPES))
    assert (types["seed"], types["steps"], types["cfg"], types["denoise"], types["width"], types["json"]) == \
        ("INT", "INT", "FLOAT", "FLOAT", "INT", "STRING")
    assert len(PromptGenLoadSettings.OUTPUT_TOOLTIPS) == len(NAMES)
    inputs = PromptGenLoadSettings.INPUT_TYPES()
    assert {"folder", "index", "auto_increment", "when_done"} <= set(inputs["required"])
    assert set(inputs["optional"]) == {"filename", "sampler_index"}
    assert "PromptGenLoadSettings" in NODE_CLASS_MAPPINGS and "PromptGenGetSetting" in NODE_CLASS_MAPPINGS


def test_get_setting_node():
    text = settings_json(collect_settings(PROMPT, positive="a cat"))
    node = PromptGenGetSetting()
    assert node.run(text, "loras.0.strength_model")["result"] == ("0.8", 1, 0.8, True)
    assert node.run(text, "resolution.width")["result"] == ("832", 832, 832.0, True)
    assert node.run(text, "loras.0.name")["result"] == ("style.safetensors", 0, 0.0, True)
    assert node.run(text, "nope", "1.5")["result"] == ("1.5", 2, 1.5, False)
    assert node.run(text, "negative_prompt")["result"] == ("", 0, 0.0, True)
    assert json.loads(node.run(text, "resolution")["result"][0])["height"] == 1216


def test_return_types_line_up_with_values():
    types = dict(zip(NAMES, PromptGenLoadSettings.RETURN_TYPES))
    for key, default in LOAD_DEFAULTS.items():
        if key not in ("sampler_name", "scheduler"):  # ComfyUI's option lists inside ComfyUI
            assert types[key] == {str: "STRING", int: "INT", float: "FLOAT"}[type(default)], key
