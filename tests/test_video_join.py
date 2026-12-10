"""Video List Loader and Join Videos: the list, the remembered clips and joining clips into one video."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from promptgen import NODE_CLASS_MAPPINGS, comfy
from promptgen.core.video_join import (SegmentList, format_time, missing_files, parse_time, parse_video_list,
                                      unique_names)

SR = 44100


@pytest.fixture
def out(tmp_path, monkeypatch):
    for module in ("promptgen.nodes.common", "promptgen.nodes.video", "promptgen.nodes.video_join"):
        monkeypatch.setattr(f"{module}.output_dir", lambda: str(tmp_path))
    monkeypatch.setattr(comfy, "output_dir", lambda: str(tmp_path))
    return tmp_path


# ---- the list ----------------------------------------------------------------------------------

def test_parse_video_list(tmp_path):
    text = f"""
    # a comment
    "{tmp_path / 'a b.mp4'}"
    clips/b.mp4 | 10 | 50
    {tmp_path / 'c.mov'} | | 20

    """
    entries = parse_video_list(text, str(tmp_path))
    assert [e.path for e in entries] == [str(tmp_path / "a b.mp4"), str(tmp_path / "clips" / "b.mp4"),
                                         str(tmp_path / "c.mov")]
    assert [(e.start_frame, e.max_frames) for e in entries] == [(None, None), (10, 50), (None, 20)]
    assert [e.name for e in entries] == ["a b", "b", "c"]
    assert missing_files(entries) == [e.path for e in entries]


@pytest.mark.parametrize("line", ["a.mp4 | x", "a.mp4 | -1", "a.mp4 | 1 | 2 | 3", "| 5"])
def test_parse_video_list_bad_lines(line):
    with pytest.raises(ValueError, match="Line 1"):
        parse_video_list(line, "/out")


def test_in_and_out_times_from_the_player(tmp_path):
    e, plain, frames_only = parse_video_list(
        "a.mp4 | in 0:05.200 | out 1:15.5\nb.mp4\nc.mp4 | 10 | 20 | in 2", str(tmp_path))
    assert (e.in_time, e.out_time) == (pytest.approx(5.2), pytest.approx(75.5))
    assert e.frame_range(30) == (156, 2265 - 156)  # frames 156 .. 2264, the out frame is not included
    assert plain.frame_range(1.0, 7, 9) == (7, 9) and not plain.has_times  # the node's own values
    assert frames_only.frame_range(25) == (50, 20)  # 'in' wins over start_frame, max_frames stays
    only_out = parse_video_list("a.mp4 | out 2", str(tmp_path))[0]
    assert only_out.frame_range(24, 0, 0) == (0, 48)


@pytest.mark.parametrize("text,seconds", [("75.5", 75.5), ("1:15.5", 75.5), ("1:02:05.040", 3725.04), ("3s", 3)])
def test_parse_and_format_time(text, seconds):
    assert parse_time(text) == pytest.approx(seconds)
    assert parse_time(format_time(seconds)) == pytest.approx(seconds)


@pytest.mark.parametrize("line", ["a.mp4 | in x", "a.mp4 | in 5 | out 4", "a.mp4 | out -1", "a.mp4 | in 1::2"])
def test_bad_times(line):
    with pytest.raises(ValueError, match="Line 1"):
        parse_video_list(line, "/out")


def test_out_before_in_from_frame_numbers_is_refused():
    e = parse_video_list("a.mp4 | 100 | | out 2", "/out")[0]
    with pytest.raises(ValueError, match="after"):
        e.frame_range(30)


# ---- remembering clips -------------------------------------------------------------------------

def test_segment_list_collects_restarts_and_survives_reload(tmp_path):
    clips = []
    for i in range(3):
        clips.append(tmp_path / f"clip{i}.mp4")
        clips[-1].write_bytes(b"x")
    file = str(tmp_path / "state" / "join.json")
    seg = SegmentList.load(file)
    seg.add(0, 3, str(clips[0]))
    seg.add(1, 3, str(clips[1]))
    seg.save()
    seg = SegmentList.load(file)  # e.g. ComfyUI was restarted
    assert seg.missing() == [2]
    seg.add(2, 3, str(clips[2]))
    assert seg.missing() == [] and seg.paths() == [str(c) for c in clips]
    seg.add(1, 3, str(clips[0]))  # redo one clip: replaces it, keeps the others
    assert seg.paths()[1] == str(clips[0])
    seg.add(0, 3, str(clips[0]))  # index 0 starts a new job
    assert seg.missing() == [1, 2]
    seg.add(0, 2, str(clips[0]))
    assert seg.total == 2 and seg.missing() == [1]
    with pytest.raises(ValueError):
        seg.add(5, 2, str(clips[0]))


def test_broken_segment_list_file_starts_fresh(tmp_path):
    (tmp_path / "j.json").write_text("{not json")
    assert SegmentList.load(str(tmp_path / "j.json")).total == 0


# ---- the example workflow ----------------------------------------------------------------------

def test_combined_workflow_matches_the_nodes():
    pytest.importorskip("torch")  # the VR180 node lists its options with torch
    wf = json.loads((Path(__file__).parent.parent / "workflows" / "mono_to_vr180_sbs_combined.json").read_text())
    nodes = {n["id"]: n for n in wf["nodes"]}
    for n in wf["nodes"]:
        cls = NODE_CLASS_MAPPINGS.get(n["type"])
        if cls is None:
            continue  # a node from another pack
        required = cls.INPUT_TYPES()["required"]
        widgets = [k for k, v in required.items()
                   if (isinstance(v[0], list) or v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN"))
                   and not v[1].get("forceInput")]
        assert len(n["widgets_values"]) == len(widgets), n["type"]
        assert [o["name"] for o in n["outputs"]] == list(cls.RETURN_NAMES), n["type"]
    for lid, a, ai, b, bi, kind in wf["links"]:
        assert lid in nodes[a]["outputs"][ai]["links"] and nodes[b]["inputs"][bi]["link"] == lid
        assert nodes[a]["outputs"][ai]["type"] == kind
    join = next(n for n in wf["nodes"] if n["type"] == "PromptGenJoinVideos")
    assert [i["name"] for i in join["inputs"]] == ["clip_path", "index", "total"]


def test_new_nodes_have_tooltips():
    for node_id in ("PromptGenVideoList", "PromptGenJoinVideos"):
        for name, spec in NODE_CLASS_MAPPINGS[node_id].INPUT_TYPES()["required"].items():
            assert len(spec) > 1 and spec[1].get("tooltip"), f"{node_id}.{name}"


# ---- joining (needs PyAV) ----------------------------------------------------------------------

def _tone(seconds, rate=SR, channels=2):
    t = np.arange(int(seconds * rate)) / rate
    return np.stack([np.sin(2 * np.pi * 440 * t)] * channels).astype(np.float32) * 0.3


def _clip(path, frames=24, fps=24, audio=True, size=(64, 32), codec="libx264", rate=SR, channels=2,
          audio_codec="aac"):
    from promptgen.core.video import EncoderSettings, VideoWriter

    container = str(path).rsplit(".", 1)[1]
    settings = EncoderSettings(codec=codec, preset="ultrafast", container=container, audio_codec=audio_codec)
    sound = _tone(frames / fps, rate, channels) if audio else None
    with VideoWriter(str(path), size[0], size[1], fps, settings, sound, rate) as w:
        w.write((np.random.rand(frames, size[1], size[0], 3) * 255).astype(np.uint8))
    return str(path)


def _frames(path):
    import av

    with av.open(path) as c:
        return sum(1 for _ in c.decode(video=0))


def test_join_keeps_every_frame_and_the_sound_in_step(tmp_path):
    av = pytest.importorskip("av")
    from promptgen.core.video import read_audio
    from promptgen.core.video_join import join_videos

    paths = [_clip(tmp_path / "a.mp4", 30, 30, codec="libx265"),
             _clip(tmp_path / "b.mp4", 24, 24, audio=False, codec="libx265"),  # silence is added
             _clip(tmp_path / "c.mp4", 45, 30, codec="libx265", rate=48000, channels=1)]
    out = str(tmp_path / "joined" / "all.mp4")
    clips = join_videos(paths, out)
    assert [float(c.duration) for c in clips] == pytest.approx([1.0, 1.0, 1.5])
    assert _frames(out) == 30 + 24 + 45
    with av.open(out) as c:
        video, audio = c.streams.video[0], c.streams.audio[0]
        assert video.codec_context.name == "hevc" and video.codec_tag == "hvc1"
        assert audio.codec_context.name == "aac" and audio.codec_context.sample_rate == SR
    sound, rate = read_audio(out)
    assert sound.shape[1] / rate == pytest.approx(3.5, abs=0.05)
    second = sound[:, int(1.2 * rate):int(1.8 * rate)]  # clip b had no sound
    assert np.abs(second).max() < 0.01 and np.abs(sound[:, int(0.2 * rate):int(0.8 * rate)]).max() > 0.1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("ext,audio_codec", [("mkv", "flac (lossless)"), ("mov", "pcm 16-bit (uncompressed)")])
def test_join_other_containers_decode_cleanly(tmp_path, ext, audio_codec):
    pytest.importorskip("av")
    from promptgen.core.video import AUDIO_CODECS
    from promptgen.core.video_join import join_videos

    codec = AUDIO_CODECS[audio_codec][0]
    paths = [_clip(tmp_path / f"{i}.{ext}", 20, 25, audio_codec=codec) for i in range(3)]
    out = str(tmp_path / f"all.{ext}")
    join_videos(paths, out)
    assert _frames(out) == 60
    result = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-f", "null", "-"], capture_output=True, text=True)
    assert result.returncode == 0 and not result.stderr.strip()
    import av

    with av.open(out) as c:
        assert c.streams.audio[0].codec_context.name == codec  # lossless sound stays lossless


def test_join_refuses_different_sizes(tmp_path):
    pytest.importorskip("av")
    from promptgen.core.video_join import join_videos

    a = _clip(tmp_path / "a.mp4", 10)
    b = _clip(tmp_path / "b.mp4", 10, size=(32, 32))
    with pytest.raises(ValueError, match="size"):
        join_videos([a, b], str(tmp_path / "out.mp4"))
    assert not (tmp_path / "out.mp4").exists()


def test_join_node_waits_for_the_last_clip_then_joins(out):
    pytest.importorskip("av")
    from promptgen.core.video_join import probe_clip
    from promptgen.nodes.video_join import PromptGenJoinVideos

    clips = [_clip(out / f"clips_{i}_180_LR.mp4", 12, 24) for i in range(3)]
    node = PromptGenJoinVideos()
    args = dict(total=3, filename_prefix="vr180/joined", add_180_LR_suffix=True, write_vr180_metadata=True,
                audio_bitrate_kbps=192, delete_clips_after_join=False)
    for i in (0, 1):
        res = node.run(clip_path=clips[i], index=i, unique_id="9", **args)
        assert res["result"][0] == "" and "Waiting" in res["result"][1]
    res = node.run(clip_path=clips[2], index=2, unique_id="9", **args)
    path = res["result"][0]
    assert path == str(out / "vr180" / "joined_00001_180_LR.mp4")
    assert float(probe_clip(path).duration) == pytest.approx(1.5)
    assert b"sv3d" in Path(path).read_bytes() and res["ui"]["saved_file"] == ["vr180/joined_00001_180_LR.mp4"]

    # Redo the middle clip only: joins again into a new file, the clips stay.
    res = node.run(clip_path=clips[1], index=1, unique_id="9", **args)
    assert res["result"][0].endswith("joined_00002_180_LR.mp4")

    # A new job (index 0) forgets the old clips; deleting the clips afterwards.
    res = node.run(clip_path=clips[0], index=0, unique_id="9", **{**args, "total": 1, "delete_clips_after_join": True})
    assert res["result"][0].endswith("joined_00003_180_LR.mp4") and not os.path.exists(clips[0])
    assert os.path.exists(clips[1])


def test_video_list_loader_walks_the_list(out):
    pytest.importorskip("av")
    pytest.importorskip("torch")
    from promptgen.nodes.video_join import PromptGenVideoList, restart_video_list

    _clip(out / "first.mp4", 10, 10)
    _clip(out / "second.mp4", 20, 10)
    node = PromptGenVideoList()
    videos = f"first.mp4\n# not this one\n{out / 'second.mp4'} | in 0.5 | out 0.9"
    restart_video_list("1")
    res = node.run(videos, unique_id="1")
    frames, fps, audio, name, index, total = res["result"]
    assert frames.shape[0] == 10 and name == "first" and (index, total) == (0, 2)
    assert res["ui"]["loaded"] == ["1/2: first.mp4"]
    res = node.run(videos, unique_id="1")
    frames, _, _, name, index, _ = res["result"]
    assert frames.shape[0] == 4 and name == "second" and index == 1 and "last one" in res["ui"]["loaded"][0]
    # After the last video the next run starts at the first again (no error, no index to reset).
    assert node.run(videos, unique_id="1")["result"][4] == 0
    # The button restarts the list half way.
    restart_video_list("1")
    assert node.run(videos, unique_id="1")["result"][4] == 0
    # A changed list starts at the first video; another node has its own place in its list.
    assert node.run(videos, unique_id="1")["result"][4] == 1
    assert node.run(videos + "\n", unique_id="1")["result"][4] == 0
    assert node.run(videos, unique_id="2")["result"][4] == 0


def test_render_and_join_all_videos_end_to_end(out):
    """What the button does: one run per video (loader -> save -> join), the last run writes the joined video.
    Same-named videos in different folders, a trimmed clip, and a cancelled first attempt."""
    pytest.importorskip("av")
    pytest.importorskip("torch")
    from promptgen.core.video import EncoderSettings, VideoWriter
    from promptgen.core.video_join import probe_clip
    from promptgen.nodes.video_join import PromptGenJoinVideos, PromptGenVideoList, restart_video_list

    (out / "Shot010").mkdir()
    (out / "Shot020").mkdir()
    _clip(out / "Shot010" / "001.mp4", 24, 24)
    _clip(out / "Shot020" / "001.mp4", 48, 24)
    videos = f"{out / 'Shot010' / '001.mp4'}\n\"{out / 'Shot020' / '001.mp4'}\" | in 0:00.500 | out 0:01.500"
    loader, join = PromptGenVideoList(), PromptGenJoinVideos()

    def one_run():  # loader -> (depth, stereo) -> save -> join, like one queued ComfyUI run
        frames, fps, audio, name, index, total = loader.run(videos, unique_id="1")["result"]
        path = str(out / "sbs" / f"{name}_180_LR.mp4")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rgb = (frames.numpy() * 255).astype(np.uint8)
        settings = EncoderSettings(codec="libx264", preset="ultrafast", container="mp4")
        with VideoWriter(path, rgb.shape[2], rgb.shape[1], fps, settings) as w:
            w.write(rgb)
        return join.run("sbs/joined", True, True, 192, False, clip_path=path, index=index, total=total,
                        unique_id="9")["result"]

    restart_video_list("1")
    one_run()                      # first attempt, cancelled after one video
    restart_video_list("1")        # button clicked again
    first = one_run()
    assert first[0] == "" and "Waiting" in first[1]
    path, status = one_run()
    assert path == str(out / "sbs" / "joined_00001_180_LR.mp4") and "Joined 2 clips" in status
    assert float(probe_clip(path).duration) == pytest.approx(2.0)  # 1 s + the trimmed 1 s
    assert sorted(os.listdir(out / "sbs")) == ["Shot010_001_180_LR.mp4", "Shot020_001_180_LR.mp4",
                                               "joined_00001_180_LR.mp4"]


def test_video_list_loader_reports_every_missing_file_up_front(out):
    from promptgen.nodes.video_join import PromptGenVideoList

    with pytest.raises(FileNotFoundError, match="2 video"):
        PromptGenVideoList().run("nope.mp4\nalso_nope.mp4")
    with pytest.raises(ValueError, match="empty"):
        PromptGenVideoList().run("# only a comment")


def test_join_node_keeps_clips_when_the_prefix_changes_between_runs(out):
    pytest.importorskip("av")
    from promptgen.nodes.video_join import PromptGenJoinVideos

    clips = [_clip(out / f"c{i}.mp4", 12, 24) for i in range(2)]
    node = PromptGenJoinVideos()
    args = dict(total=2, add_180_LR_suffix=False, write_vr180_metadata=False, audio_bitrate_kbps=192,
                delete_clips_after_join=False, unique_id="5")
    res = node.run(clip_path=clips[0], index=0, filename_prefix="vr180/strength0.1", **args)
    assert "Waiting for clip(s) 1" in res["result"][1]
    res = node.run(clip_path=clips[1], index=1, filename_prefix="vr180/strength0.3", **args)
    assert res["result"][0] == str(out / "vr180" / "strength0.3_00001.mp4")


def test_join_node_joins_typed_files_right_away(out):
    pytest.importorskip("av")
    from promptgen.core.video_join import probe_clip
    from promptgen.nodes.video_join import PromptGenJoinVideos

    _clip(out / "a.mp4", 12, 24)
    b = _clip(out / "b.mp4", 24, 24)
    res = PromptGenJoinVideos().run("vr180/joined", True, False, 192, False,
                                    join_these_files=f"a.mp4\n# skipped\n\"{b}\"\n", unique_id="3")
    assert res["result"][0].endswith("joined_00001_180_LR.mp4")
    assert float(probe_clip(res["result"][0]).duration) == pytest.approx(1.5)
    with pytest.raises(FileNotFoundError, match="1 file"):
        PromptGenJoinVideos().run("vr180/joined", True, False, 192, False, join_these_files="nope.mp4")


def test_unique_names_for_videos_with_the_same_file_name(tmp_path):
    text = "Shot010/001.mp4\nShot020/001.mp4\nShot010/002.mp4\nShot010/002.mp4\nother.mp4"
    names = unique_names(parse_video_list(text, str(tmp_path)))
    assert names == ["Shot010_001", "Shot020_001", "Shot010_002", "Shot010_002_2", "other"]


def test_several_render_and_join_batches_in_the_queue(out):
    """Each click of the button is one batch: its runs carry the batch and the video number, and the settings of
    that moment (here the prefix). Batches waiting in the queue each get their own joined video, even if their
    runs were mixed, and a plain Run in between doesn't disturb them."""
    pytest.importorskip("av")
    pytest.importorskip("torch")
    from promptgen.core.video import EncoderSettings, VideoWriter
    from promptgen.nodes.video_join import PromptGenJoinVideos, PromptGenVideoList

    (out / "Shot010").mkdir()
    (out / "Shot020").mkdir()
    _clip(out / "Shot010" / "001.mp4", 24, 24)
    _clip(out / "Shot020" / "001.mp4", 48, 24)
    videos = f"{out / 'Shot010' / '001.mp4'}\n{out / 'Shot020' / '001.mp4'}"
    loader, join = PromptGenVideoList(), PromptGenJoinVideos()

    def run(batch, index, prefix):
        job = json.dumps({"batch": batch, "index": index}) if batch else ""
        frames, fps, _, name, i, total = loader.run(videos, job=job, unique_id="1")["result"]
        path = str(out / prefix / f"{name}.mp4")
        n = 2
        while os.path.exists(path):  # like ComfyUI's save nodes: never overwrite
            path, n = str(out / prefix / f"{name}_{n}.mp4"), n + 1
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rgb = (frames.numpy() * 255).astype(np.uint8)
        with VideoWriter(path, rgb.shape[2], rgb.shape[1], fps,
                         EncoderSettings(codec="libx264", preset="ultrafast", container="mp4")) as w:
            w.write(rgb)
        return join.run(f"{prefix}/joined", False, False, 192, False, clip_path=path, index=i, total=total,
                        batch=batch or "", unique_id="9")["result"]

    results = [run("A", 0, "s01"), run("B", 0, "s03"), run(None, 0, "plain"), run("A", 1, "s01"),
               run("B", 1, "s03")]
    assert [r[0] != "" for r in results] == [False, False, False, True, True]
    assert results[3][0] == str(out / "s01" / "joined_00001.mp4")
    assert results[4][0] == str(out / "s03" / "joined_00001.mp4")
    # Same batch settings queued twice: two joined videos, the clips get _2 names and are still found.
    for batch in ("C", "D"):
        run(batch, 0, "s03")
        last = run(batch, 1, "s03")
    assert last[0] == str(out / "s03" / "joined_00003.mp4") and "Joined 2 clips" in last[1]
    assert not [f for f in os.listdir(out / ".promptgen_join") if f.startswith("batch_")]
    with pytest.raises(ValueError, match="list now has 2"):
        loader.run(videos, job=json.dumps({"batch": "E", "index": 5}), unique_id="1")
