from promptgen.core.random_values import random_float
from promptgen.core.settings import collect_settings
from promptgen.nodes.random_float import PromptGenRandomFloat


def test_same_seed_same_value_and_stays_in_range():
    values = [random_float(seed, 4.0, 8.0, 0.0) for seed in range(200)]
    assert all(4.0 <= v <= 8.0 for v in values)
    assert len(set(values)) > 150
    assert random_float(42, 4.0, 8.0, 0.0) == random_float(42, 4.0, 8.0, 0.0)


def test_step_gives_clean_multiples_including_both_ends():
    values = {random_float(seed, 4.0, 8.0, 0.5) for seed in range(500)}
    assert values == {4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0}
    tenths = {random_float(seed, 1.0, 1.5, 0.1) for seed in range(500)}
    assert tenths == {1.0, 1.1, 1.2, 1.3, 1.4, 1.5}  # no 1.2000000000000002


def test_min_above_max_is_swapped_and_equal_bounds_work():
    assert 4.0 <= random_float(1, 8.0, 4.0, 0.0) <= 8.0
    assert random_float(1, 5.0, 5.0, 0.1) == 5.0


def test_node_outputs_value_and_text():
    out = PromptGenRandomFloat().run(4.0, 8.0, 0.5, 7)
    value, text = out["result"]
    assert value == random_float(7, 4.0, 8.0, 0.5) and text == str(value)
    assert out["ui"]["text"] == [text]
    assert PromptGenRandomFloat.INPUT_TYPES()["required"]["seed"][1]["control_after_generate"] is True


def test_save_settings_records_the_generated_cfg():
    prompt = {
        "3": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20, "cfg": ["30", 0], "sampler_name": "euler",
                                                   "scheduler": "normal", "denoise": 1.0}},
        "30": {"class_type": "PromptGenRandomFloat", "inputs": {"min": 4.0, "max": 8.0, "step": 0.5, "seed": 99}},
    }
    expected = PromptGenRandomFloat().run(4.0, 8.0, 0.5, 99)["result"][0]
    assert collect_settings(prompt)["samplers"][0]["cfg"] == expected


def test_save_settings_follows_a_linked_seed_and_falls_back_to_a_label():
    prompt = {
        "3": {"class_type": "KSampler", "inputs": {"cfg": ["30", 0], "steps": 20, "sampler_name": "euler"}},
        "30": {"class_type": "PromptGenRandomFloat", "inputs": {"min": 2.0, "max": 3.0, "step": 0.0,
                                                                "seed": ["31", 0]}},
        "31": {"class_type": "PrimitiveInt", "inputs": {"value": 5}},
    }
    assert collect_settings(prompt)["samplers"][0]["cfg"] == random_float(5, 2.0, 3.0, 0.0)
    prompt["30"]["inputs"]["seed"] = ["32", 0]
    prompt["32"] = {"class_type": "SomethingElse", "inputs": {"a": 1, "b": 2}}
    assert collect_settings(prompt)["samplers"][0]["cfg"] == "(from PromptGenRandomFloat node 30)"
