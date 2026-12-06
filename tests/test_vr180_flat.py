"""VR180 -> flat: projection, stereo depth, keeping one eye, single images and the nodes."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from promptgen import comfy  # noqa: E402
from promptgen.core import vr180, vr180_flat as vf  # noqa: E402

H, W = 135, 240


def _texture(seed=0, h=H, w=W, noise=0.3, smooth=4):
    g = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 3, h // smooth, w // smooth, generator=g)
    tex = torch.nn.functional.interpolate(coarse, size=(h, w), mode="bicubic").clamp(0, 1)
    return ((1 - noise) * tex + noise * torch.rand(1, 3, h, w, generator=g)).permute(0, 2, 3, 1)


def _scene():
    """Background at 4 m with a box at 1.5 m, as inverse depth."""
    inv = torch.full((1, H, W), 1 / 4.0)
    inv[:, 40:95, 80:160] = 1 / 1.5
    return inv


def _sbs(frames, inv, ipd=64, eye=720, keep="none (shift both eyes)"):
    s = vr180.StereoSettings(hfov_deg=90, ipd_mm=ipd, eye_size=eye, depth_blur_px=0, straight_edges=False,
                             keep_eye=keep)
    return vr180.render_sbs(frames, inv, s)


def _to_fisheye(sbs, n):
    """Re-project half equirect eyes to 180° equidistant fisheye circles."""
    t = (torch.arange(n) + 0.5) / n * 2 - 1
    ys, xs = torch.meshgrid(t, t, indexing="ij")
    r = torch.sqrt(xs ** 2 + ys ** 2)
    th, phi = r * torch.pi / 2, torch.atan2(ys, xs)
    d = torch.stack([torch.sin(th) * torch.cos(phi), torch.sin(th) * torch.sin(phi), torch.cos(th)], -1)
    eyes = [vf.flat_view_dirs(e, d, vf.FlatSettings()) * (r <= 1)[..., None]
            for e in vf.split_eyes(sbs, vf.LAYOUTS[0])]
    return torch.cat(eyes, 2)


@pytest.mark.parametrize("projection", vf.PROJECTIONS)
def test_flat_view_undoes_the_vr180_projection(projection):
    frames = _texture(noise=0, smooth=12)
    sbs = _sbs(frames, torch.zeros(1, H, W), ipd=0, eye=1024)
    if projection.startswith("fisheye"):
        sbs = _to_fisheye(sbs, 1024)
    out = vf.convert(sbs, vf.FlatSettings(projection=projection, hfov_deg=90, width=W, height=H), False).image
    assert out.shape == (1, H, W, 3)
    assert float((out - frames)[:, 3:-3, 3:-3].abs().mean()) < 0.01


def test_layouts_and_eye_choice():
    left, right = torch.zeros(1, 8, 8, 3), torch.ones(1, 8, 8, 3)
    for layout, pic in [(vf.LAYOUTS[0], torch.cat([left, right], 2)), (vf.LAYOUTS[1], torch.cat([right, left], 2)),
                        (vf.LAYOUTS[2], torch.cat([left, right], 1)), (vf.LAYOUTS[3], torch.cat([right, left], 1))]:
        a, b = vf.split_eyes(pic, layout)
        assert a.sum() == 0 and b.min() == 1, layout


def test_yaw_and_pitch_turn_the_view():
    # a dot straight ahead appears left of centre when looking right, and below centre when looking up
    n = 512
    sbs = torch.zeros(1, n, 2 * n, 3)
    sbs[:, n // 2 - 4: n // 2 + 4, n // 2 - 4: n // 2 + 4] = 1
    sbs[:, n // 2 - 4: n // 2 + 4, n + n // 2 - 4: n + n // 2 + 4] = 1

    def centre(**kw):
        img = vf.convert(sbs, vf.FlatSettings(width=200, height=200, hfov_deg=60, **kw), False).image[0, ..., 0]
        ys, xs = torch.nonzero(img > 0.5, as_tuple=True)
        return float(xs.float().mean()), float(ys.float().mean())

    assert centre() == pytest.approx((100, 100), abs=1.5)
    assert centre(yaw_deg=15)[0] < 80 and centre(pitch_deg=15)[1] > 120


@pytest.mark.parametrize("eye", ["left", "right"])
def test_depth_from_stereo_pair(eye):
    frames, inv = _texture(), _scene()
    sbs = _sbs(frames, inv)
    s = vf.FlatSettings(eye=eye, hfov_deg=90, width=W, height=H, depth_width=W, min_depth_m=0.5)
    res = vf.convert(sbs, s)
    z = 1 / res.inv_depth.clamp(min=1e-6)
    assert float(z[0, 5:30, 5:70].median()) == pytest.approx(4.0, rel=0.08)
    assert float(z[0, 50:85, 95:145].median()) == pytest.approx(1.5, rel=0.05)
    wrong = ((res.inv_depth - inv).abs() > 0.06)[0, 4:-4, 4:-4].float().mean()
    assert float(wrong) < 0.06
    assert res.stats["matched_percent"] > 80


def test_depth_with_yaw_and_pitch_is_z_depth_of_the_output_view():
    # a wall 2 m away straight ahead: looking 20° to the side its z-depth along the view is 2 / cos(20°) at
    # the centre of the output
    frames = _texture(1, 270, 480)
    sbs = vr180.render_sbs(frames, torch.full((1, 270, 480), 0.5),
                           vr180.StereoSettings(hfov_deg=100, eye_size=1024, depth_blur_px=0, straight_edges=False))
    s = vf.FlatSettings(hfov_deg=40, yaw_deg=20, pitch_deg=5, width=160, height=120, depth_width=320)
    z = 1 / vf.convert(sbs, s).inv_depth.clamp(min=1e-6)
    import math
    expected = 2 / (math.cos(math.radians(20)) * math.cos(math.radians(5)))
    assert float(z[0, 50:70, 70:90].median()) == pytest.approx(expected, rel=0.06)


def test_depth_conversions_round_trip_with_the_stereo_node_formats():
    inv = torch.tensor([[[0.0, 0.1, 0.5, 2.0]]])
    metric = vf.inv_to_metric(inv, 1000)
    assert metric[0, 0].tolist() == pytest.approx([1000, 10, 2, 0.5])
    back = vr180.to_inverse_depth(metric, "metric depth (meters)", min_depth_m=0.1)
    assert back[0, 0, 1:].tolist() == pytest.approx([0.1, 0.5, 2.0])
    prev = vf.inv_to_preview(inv, 0.5, 20)
    back = vr180.to_inverse_depth(prev, "disparity map, near = white", near_m=0.5, far_m=20, min_depth_m=0.1)
    assert back[0, 0, 1:].tolist() == pytest.approx([0.1, 0.5, 2.0], abs=1e-6)


def test_fill_from_background_takes_the_farther_neighbour():
    disp = torch.tensor([[[5.0, 0.0, 0.0, 2.0, 0.0]]])
    valid = torch.tensor([[[True, False, False, True, False]]])
    assert vf.fill_from_background(disp, valid)[0, 0].tolist() == [5, 2, 2, 2, 2]


# ---- keeping the original as one eye --------------------------------------------------------

@pytest.mark.parametrize("keep,kept,other", [("left (original = left eye)", 0, 1),
                                             ("right (original = right eye)", 1, 0)])
def test_keep_original_eye(keep, kept, other):
    frames, inv = _texture(), _scene()
    s = vr180.StereoSettings(hfov_deg=90, eye_size=512, depth_blur_px=0, keep_eye=keep)
    eyes = vr180.render_eyes(frames, inv, s)
    flat, _ = vr180.render_eyes(frames, inv, s, ipd_mm=0.0)
    assert torch.allclose(eyes[kept], flat)        # the kept eye is the original, not shifted
    assert not torch.allclose(eyes[other], flat)
    # the 3D is as strong: the other eye is shifted by the full IPD
    both = vr180.render_eyes(frames, inv, vr180.StereoSettings(hfov_deg=90, eye_size=512, depth_blur_px=0))
    sign = 1 if kept == 0 else -1
    assert s.eye_offsets()[other] == pytest.approx(sign * 0.064)
    assert vr180.StereoSettings().eye_offsets() == pytest.approx((-0.032, 0.032))
    assert eyes[0].shape == both[0].shape


def test_kept_eye_round_trips_through_vr180_to_flat():
    frames, inv = _texture(), _scene()
    sbs = _sbs(frames, inv, eye=1024, keep="left (original = left eye)")
    res = vf.convert(sbs, vf.FlatSettings(hfov_deg=90, width=W, height=H, depth_width=W))
    flat = _sbs(frames, inv, ipd=0, eye=1024)  # the same pixels without any shift
    expected = vf.convert(flat, vf.FlatSettings(hfov_deg=90, width=W, height=H), False).image
    assert torch.allclose(res.image, expected, atol=1e-4)
    z = 1 / res.inv_depth.clamp(min=1e-6)
    assert float(z[0, 50:85, 95:145].median()) == pytest.approx(1.5, rel=0.05)


# ---- nodes ----------------------------------------------------------------------------------

def _defaults(cls):
    req = cls.INPUT_TYPES()["required"]
    return {k: v[1]["default"] for k, v in req.items() if isinstance(v[1], dict) and "default" in v[1]}


@pytest.fixture
def out(tmp_path, monkeypatch):
    for module in ("promptgen.nodes.batch", "promptgen.nodes.common", "promptgen.nodes.video"):
        monkeypatch.setattr(f"{module}.output_dir", lambda: str(tmp_path))
    monkeypatch.setattr(comfy, "output_dir", lambda: str(tmp_path))
    monkeypatch.setattr("promptgen.nodes.vr180_flat.torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr("promptgen.nodes.video.torch_device", lambda: torch.device("cpu"))
    return tmp_path


def test_vr180_to_flat_node_on_a_single_image(out):
    from promptgen.nodes.vr180_flat import PromptGenVR180ToFlat

    sbs = _sbs(_texture(), _scene())
    kw = {**_defaults(PromptGenVR180ToFlat), "width": W, "height": H, "depth_resolution": W}
    res = PromptGenVR180ToFlat().run(images=sbs, **kw)
    image, other, depth, preview, info = res["result"]
    assert image.shape == other.shape == depth.shape == preview.shape == (1, H, W, 3)
    assert float(depth[0, 50:85, 95:145, 0].median()) == pytest.approx(1.5, rel=0.05)
    assert 0 <= float(preview.min()) and float(preview.max()) <= 1
    assert "nearest" in info and res["ui"]["text"] == [info]

    no_depth = PromptGenVR180ToFlat().run(images=sbs, **{**kw, "estimate_depth": False})["result"]
    assert no_depth[2].abs().sum() == 0 and "nearest" not in no_depth[4]


def test_batch_vr180_video_to_flat_streams_a_file(out):
    pytest.importorskip("av")
    from promptgen.core.video import EncoderSettings, VideoWriter
    from promptgen.nodes.vr180_flat import PromptGenBatchVR180ToFlat

    sbs = _sbs(_texture(), _scene(), eye=256)
    folder = out / "vr"
    folder.mkdir()
    frames = (sbs[0].numpy() * 255).astype(np.uint8)
    t = np.arange(44100) / 44100
    tone = np.stack([np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32) * 0.3
    with VideoWriter(str(folder / "trip_180_LR.mp4"), 512, 256, 10, EncoderSettings(preset="ultrafast", crf=10),
                     tone, 44100) as w:
        w.write(np.stack([frames] * 5))
    kw = {**_defaults(PromptGenBatchVR180ToFlat), "folder": str(folder), "width": 96, "height": 64,
          "hfov_deg": 70, "depth_resolution": 128, "chunk_size": 2, "max_frames": 3, "temporal_smoothing": 0.5}
    res = PromptGenBatchVR180ToFlat().run(**kw, unique_id="1")
    image, other, depth, preview, fps, audio, name, index, total = res["result"]
    assert image.shape == (3, 64, 96, 3) and depth.shape == (3, 64, 96, 3)
    assert other.shape == (1, 64, 64, 3)  # keep_other_eye is off by default
    assert fps == pytest.approx(10) and name == "trip_180_LR" and (index, total) == (0, 1)
    assert audio["waveform"].shape[-1] == pytest.approx(0.3 * 44100, abs=50)


def test_save_vr180_image(out):
    from PIL import Image

    from promptgen.nodes.video import PromptGenSaveVR180Image, PromptGenVR180

    kw = {**_defaults(PromptGenVR180), "resolution": "custom", "depth_format": "metric depth (meters)",
          "keep_original_eye": "left (original = left eye)"}
    clip = PromptGenVR180().run(**kw, images=torch.rand(1, 36, 64, 3), depth=torch.full((1, 36, 64, 3), 2.0),
                                advanced={"custom_eye_size": 128})["result"][0]
    assert clip.settings.keep_eye.startswith("left")
    res = PromptGenSaveVR180Image().run(clip, "vr180/", "jpg", 90, True, name="photo")
    assert res["ui"]["images"] == [{"filename": "photo_180_LR.jpg", "subfolder": "vr180", "type": "output"}]
    assert Image.open(res["result"][0]).size == (256, 128)
    res = PromptGenSaveVR180Image().run(clip, "vr180/", "png", 90, False)
    assert res["ui"]["images"][0]["filename"] == "vr180_00001.png"


def test_new_inputs_have_tooltips_and_keep_eye_is_last():
    from promptgen import NODE_CLASS_MAPPINGS
    from promptgen.nodes.video import PromptGenVR180

    assert list(PromptGenVR180.INPUT_TYPES()["required"])[-1] == "keep_original_eye"
    for node_id in ("PromptGenVR180ToFlat", "PromptGenBatchVR180ToFlat", "PromptGenSaveVR180Image"):
        types = NODE_CLASS_MAPPINGS[node_id].INPUT_TYPES()
        for group in ("required", "optional"):
            for name, spec in types.get(group, {}).items():
                assert len(spec) > 1 and spec[1].get("tooltip"), f"{node_id}.{name}"


@pytest.mark.parametrize("name", ["vr180_to_flat_video.json", "vr180_to_flat_image.json", "mono_to_vr180_image.json",
                                  "mono_to_vr180_sbs.json", "trapezium_warp.json",
                                  "person_cutout_composite.json"])
def test_example_workflows_match_the_nodes(name):
    import json
    from pathlib import Path

    from promptgen import NODE_CLASS_MAPPINGS

    wf = json.loads((Path(__file__).parent.parent / "workflows" / name).read_text())
    nodes = {n["id"]: n for n in wf["nodes"]}
    for n in wf["nodes"]:
        cls = NODE_CLASS_MAPPINGS.get(n["type"])
        if cls is None:
            continue  # a ComfyUI core node
        required = cls.INPUT_TYPES()["required"]
        widgets = [k for k, v in required.items()
                   if (isinstance(v[0], list) or v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN"))
                   and not v[1].get("forceInput")]
        assert len(n["widgets_values"]) == len(widgets), n["type"]
        assert [o["name"] for o in n["outputs"]] == list(getattr(cls, "RETURN_NAMES", ())), n["type"]
    for lid, a, ai, b, bi, kind in wf["links"]:
        assert lid in nodes[a]["outputs"][ai]["links"] and nodes[b]["inputs"][bi]["link"] == lid
        assert nodes[a]["outputs"][ai]["type"] == kind
