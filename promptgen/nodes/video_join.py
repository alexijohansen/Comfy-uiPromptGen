"""Video List Loader and Join Videos: process a list of videos one run at a time, then join the results.

Typical use (workflows/mono_to_vr180_sbs_combined.json): Video List Loader -> depth -> Depth to VR180
Stereo -> Save VR180 Video (one clip per run) -> Join Videos. Each run holds only one clip in memory.
On the run of the last clip, Join Videos glues all the clips together into one video.
"""

from __future__ import annotations

import hashlib
import json
import os

from ..comfy import VIDEO_CATEGORY, check_interrupted, log, output_dir
from ..core.filenames import clean_name, display_path, unique_file_path
from ..core.video import VideoStream, inject_vr180_metadata
from ..core.video_join import (SegmentList, join_videos, missing_files, parse_video_list, resolve_list_path,
                               unique_names)
from .video import PromptGenBatchVideo, _preview

# ---- Video List Loader -----------------------------------------------------------------------


# Where each Video List Loader is in its list: {node id: {"list": signature of the list, "next": position}}.
# In memory only: after a ComfyUI restart the list starts at the first video again.
_progress: dict[str, dict] = {}


def restart_video_list(node_id: str | None = None) -> None:
    """Start a loader's list at the first video again (all loaders without node_id).
    Called by the 'Render & join all videos' button before it queues the runs."""
    if node_id is None:
        _progress.clear()
    else:
        _progress.pop(str(node_id), None)


def _job_index(job: str, total: int) -> int | None:
    """The video number the button stamped on this run, or None for a plain Run."""
    if not str(job or "").strip():
        return None
    try:
        index = int(json.loads(job)["index"])
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"Bad job from the Render & join button: {job!r}") from e
    if not 0 <= index < total:
        raise ValueError(f"Video {index + 1} was queued, but the list now has {total} video(s). "
                         "Click Render & join all videos again.")
    return index


class PromptGenVideoList:
    DESCRIPTION = (
        "Type your videos, one per line, in the order they should play, and click 'Render & join all videos'. "
        "Each video goes through the workflow in its own run (only one video is in memory at a time), and Join "
        "Videos combines the results after the last one. Use 'Trim…' to set where each video starts and ends."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "FLOAT", "AUDIO", "STRING", "INT", "INT")
    RETURN_NAMES = ("frames", "fps", "audio", "name", "index", "total")
    OUTPUT_TOOLTIPS = ("All loaded frames.", "Frames per second; connect to the save node.",
                       "The sound for the loaded frames (empty if the video has none).",
                       "File name without extension; connect to the save node's name.",
                       "Position in the list (0 is the first line); connect to Join Videos.",
                       "Number of videos in the list; connect to Join Videos.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "videos": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "One video per line, in the order they should play. A full path like "
                               "D:\\clips\\beach.mp4 (quotes are fine), or a path inside ComfyUI's output "
                               "folder. Lines starting with # are skipped. Trim with the Trim… button."}),
            },
            "optional": {
                # Filled in by the 'Render & join all videos' button for each queued run (hidden on the node):
                # {"batch": "...", "index": n}. Empty for a plain Run, which takes the next video.
                "job": ("STRING", {"default": ""}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # every run loads the next video, so it must always run

    def run(self, videos, job="", unique_id=None, **_old_widgets):
        entries = parse_video_list(videos, output_dir())
        total = len(entries)
        if total == 0:
            raise ValueError("The video list is empty. Put one video path per line.")
        missing = missing_files(entries)
        if missing:  # checked on every run, so a typo shows up before hours of work, not at the end
            raise FileNotFoundError(f"{len(missing)} video(s) in the list not found:\n" + "\n".join(missing))

        position = _job_index(job, total)
        if position is None:
            # A plain Run: the next video of the list. A changed or finished list starts at the first video.
            key = str(unique_id)
            signature = hashlib.sha1(str(videos).encode("utf-8")).hexdigest()
            state = _progress.get(key)
            if state is None or state["list"] != signature or state["next"] >= total:
                state = _progress[key] = {"list": signature, "next": 0}
            position = state["next"]
            state["next"] += 1

        entry = entries[position]
        fps = VideoStream(entry.path).fps if entry.has_times else 1.0
        first, count = entry.frame_range(fps)
        frames, fps, audio = PromptGenBatchVideo().load(entry.path, first, count)
        status = f"{position + 1}/{total}: {os.path.basename(entry.path)}"
        if position == total - 1:
            status += " (the last one: Join Videos combines them after this run)"
        log.info("Video List Loader: %s", status)
        return {
            "ui": {"loaded": [status]},
            "result": (frames, fps, audio, unique_names(entries)[position], position, total),
        }


# ---- Join Videos -----------------------------------------------------------------------------

def segment_list_file(key: str, out: str) -> str:
    """Where the clips of one joined video are remembered (one file per Join Videos node)."""
    key = clean_name(key) or "joined"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    readable = "".join(c if c.isalnum() else "_" for c in key)[-40:]
    return os.path.join(out, ".promptgen_join", f"{readable}_{digest}.json")


class PromptGenJoinVideos:
    DESCRIPTION = (
        "Collects the clip saved on each run (e.g. by Save VR180 Video) and, on the run of the last clip, joins "
        "them in list order into one video. The picture is copied as it is (fast, no quality loss); only the "
        "sound is re-encoded, with silence for clips that have none. Index 0 starts a new joined video. Re-running "
        "one clip later replaces it and joins again. All clips need the same resolution and encoder settings. "
        "To join clips you already have, type their paths into join_these_files and queue."
    )
    CATEGORY = VIDEO_CATEGORY
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("path", "status")
    OUTPUT_TOOLTIPS = ("Full path of the joined video; empty until the last clip is done.",
                       "What happened on this run.")
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "filename_prefix": ("STRING", {"default": "vr180/joined",
                                               "tooltip": "Folder and/or prefix of the joined video inside the "
                                                          "output folder. You can change it between runs."}),
                "add_180_LR_suffix": ("BOOLEAN", {"default": True,
                                                  "tooltip": "Add _180_LR to the file name, which is how DeoVR, "
                                                             "Skybox and HereSphere know it's 180° side by side."}),
                "write_vr180_metadata": ("BOOLEAN", {"default": True,
                                                     "tooltip": "Write VR180 info into the joined file (mp4/mov)."}),
                "audio_bitrate_kbps": ("INT", {"default": 320, "min": 64, "max": 512, "step": 32,
                                               "tooltip": "For aac / opus sound. Lossless sound stays lossless."}),
                "delete_clips_after_join": ("BOOLEAN", {"default": False,
                                                        "tooltip": "Delete the single clips once the joined video "
                                                                   "is written. Off keeps them, so one clip can be "
                                                                   "redone and joined again."}),
            },
            "optional": {
                "clip_path": ("STRING", {"forceInput": True,
                                         "tooltip": "The path output of Save VR180 Video (the clip of this run)."}),
                "index": ("INT", {"forceInput": True, "tooltip": "index from the Video List Loader."}),
                "total": ("INT", {"forceInput": True, "tooltip": "total from the Video List Loader."}),
                # Filled in by the 'Render & join all videos' button (hidden on the node): every click is its own
                # batch, so several batches can wait in the queue and each is joined into its own video.
                "batch": ("STRING", {"default": ""}),
                "join_these_files": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Optional: clips you already have, one path per line, in order. When this has any "
                               "paths, they are joined right away and clip_path / index / total are ignored. Leave "
                               "it empty for the normal one-clip-per-run use."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def run(self, filename_prefix, add_180_LR_suffix, write_vr180_metadata, audio_bitrate_kbps,
            delete_clips_after_join, clip_path=None, index=None, total=None, join_these_files="", batch="",
            unique_id=None):
        out = output_dir() or os.getcwd()
        listed = [resolve_list_path(line, out) for line in str(join_these_files or "").splitlines()
                  if line.strip() and not line.strip().startswith("#")]
        if listed:
            missing_paths = [p for p in listed if not os.path.isfile(p)]
            if missing_paths:
                raise FileNotFoundError(f"{len(missing_paths)} file(s) in join_these_files not found:\n"
                                        + "\n".join(missing_paths))
            segments = SegmentList(segment_list_file(f"files_{unique_id or filename_prefix}", out), len(listed),
                                   dict(enumerate(listed)))
        else:
            if clip_path is None or index is None or total is None:
                raise ValueError("Connect clip_path, index and total, or type the clips to join into "
                                 "join_these_files.")
            if not clip_path or not os.path.isfile(clip_path):
                raise FileNotFoundError(f"Clip not found: {clip_path!r}. Connect the path output of the save node.")
            # One list per Join Videos node, so changing filename_prefix between runs doesn't lose clips.
            key = (f"batch_{batch}" if batch else f"node_{unique_id}" if unique_id is not None
                   else filename_prefix)
            segments = SegmentList.load(segment_list_file(key, out))
            segments.add(int(index), int(total), os.path.abspath(clip_path))
            segments.save()

            missing = segments.missing()
            if missing:
                shown = ", ".join(str(i) for i in missing[:10]) + (" ..." if len(missing) > 10 else "")
                status = f"Clip {index + 1}/{total} saved. Waiting for clip(s) {shown} (0 is the first)."
                log.info("Join Videos: %s", status)
                return {"ui": {"text": [status]}, "result": ("", status)}

        ext = os.path.splitext(segments.paths()[0])[1].lower() or ".mp4"
        path = unique_file_path(filename_prefix, None, out, ext, suffix="_180_LR" if add_180_LR_suffix else "",
                                default_prefix="vr180/joined")
        clips = join_videos(segments.paths(), path, audio_bitrate_kbps, check_interrupted)
        if write_vr180_metadata and ext in (".mp4", ".mov") and not inject_vr180_metadata(path):
            log.warning("Could not add VR180 metadata to %s (the _180_LR name still works).", path)
        seconds = float(sum(c.duration for c in clips))
        status = f"Joined {len(clips)} clips ({seconds:.1f} s) into {display_path(path, out)}"
        if delete_clips_after_join:
            for clip in segments.paths():
                try:
                    os.remove(clip)
                except OSError as e:
                    log.warning("Could not delete %s: %s", clip, e)
            segments.segments = {}
            status += " and deleted the single clips"
        segments.joined = path
        if batch and not listed:
            try:  # a batch is done for good: forget its list
                os.remove(segments.file)
            except OSError:
                pass
        elif not listed:
            segments.save()
        log.info("Join Videos: %s", status)
        ui = _preview(path)
        ui["text"] = [status]
        return {"ui": ui, "result": (path, status)}
