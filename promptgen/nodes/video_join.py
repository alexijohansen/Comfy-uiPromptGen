"""Video List Loader and Join Videos: process a list of videos one run at a time, then join the results.

Typical use (workflows/mono_to_vr180_sbs_combined.json): Video List Loader -> depth -> Depth to VR180
Stereo -> Save VR180 Video (one clip per run) -> Join Videos. Each run holds only one clip in memory.
On the run of the last clip, Join Videos glues all the clips together into one video.
"""

from __future__ import annotations

import hashlib
import os

from ..comfy import VIDEO_CATEGORY, check_interrupted, log, output_dir
from ..core.counting import batch_position, reset_counter, take_number
from ..core.filenames import clean_name, display_path, unique_file_path
from ..core.video import VideoStream, inject_vr180_metadata
from ..core.video_join import SegmentList, join_videos, missing_files, parse_video_list, resolve_list_path
from .batch import WHEN_DONE
from .common import INT_MAX, AutoIncrementNode, auto_increment_input, frame_range_inputs
from .video import PromptGenBatchVideo, _preview

# ---- Video List Loader -----------------------------------------------------------------------


def _skip_rest():
    """An output value that makes ComfyUI skip the nodes after this one, without an error."""
    try:
        from comfy_execution.graph_utils import ExecutionBlocker
    except ImportError:
        try:
            from comfy_execution.graph import ExecutionBlocker
        except ImportError:  # outside ComfyUI (tests)
            return None
    return ExecutionBlocker(None)


def _file_stamp(path: str) -> str:
    try:
        st = os.stat(path)
        return f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return "missing"


class PromptGenVideoList(AutoIncrementNode):
    DESCRIPTION = (
        "Loads one video from a list you type, one video per line, in the order of the list. With auto_increment "
        "on, each run loads the next video, so 'Queue all videos' processes the whole list one video per run "
        "(only one video is in memory at a time). A line can also trim its video: 'path | start_frame | "
        "max_frames'. Connect index and total to Join Videos to get one video at the end."
    )
    CATEGORY = VIDEO_CATEGORY
    FUNCTION = "run"
    KIND = "video_list"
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
                               "D:\\clips\\beach.mp4 (quotes are fine), or a path inside ComfyUI's output folder. "
                               "Optional trim: 'path | start_frame | max_frames'. Lines starting with # are "
                               "skipped."}),
                "index": ("INT", {"default": 0, "min": 0, "max": INT_MAX,
                                  "tooltip": "Which line to load: 0 is the first video."}),
                "auto_increment": auto_increment_input("On: every run loads the next video. Off: the same video "
                                                       "every run."),
                "when_done": (WHEN_DONE, {"default": "stop",
                                          "tooltip": "After the last video: stop with a message, or start over "
                                                     "at the first."}),
                **frame_range_inputs("Load"),
            },
            "hidden": cls.HIDDEN,
        }

    @classmethod
    def fixed_fingerprint(cls, videos="", index=0, start_frame=0, max_frames=0, **kwargs):
        try:
            stamps = [_file_stamp(e.path) for e in parse_video_list(videos, output_dir())]
        except ValueError as e:
            stamps = [str(e)]
        return f"{videos}|{index}|{start_frame}|{max_frames}|{stamps}"

    def run(self, videos, index, auto_increment, when_done, start_frame=0, max_frames=0, unique_id=None):
        entries = parse_video_list(videos, output_dir())
        total = len(entries)
        if total == 0:
            raise ValueError("The video list is empty. Put one video path per line.")
        missing = missing_files(entries)
        if missing:  # checked on every run, so a typo shows up before hours of work, not at the end
            raise FileNotFoundError(f"{len(missing)} video(s) in the list not found:\n" + "\n".join(missing))

        index = take_number((self.KIND, unique_id), index, auto_increment)
        try:
            position, next_index = batch_position(index, total, when_done)
        except RuntimeError:
            # Not an error: the list is done. The nodes after this one are skipped and the index goes back to 0.
            status = f"All {total} videos are done. Index is back at 0: queue again to start over."
            log.info("Video List Loader: %s", status)
            reset_counter((self.KIND, unique_id))
            return {"ui": {"reset_number": [0], "loaded": [status], "done": [True]},
                    "result": tuple(_skip_rest() for _ in self.RETURN_TYPES)}
        entry = entries[position]
        fps = VideoStream(entry.path).fps if entry.has_times else 1.0
        first, count = entry.frame_range(fps, start_frame, max_frames)
        frames, fps, audio = PromptGenBatchVideo().load(entry.path, first, count)
        return {
            "ui": {"next_number": [next_index if auto_increment else index],
                   "loaded": [f"{position + 1}/{total}: {os.path.basename(entry.path)}"]},
            "result": (frames, fps, audio, entry.name, position, total),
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
                "join_these_files": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Optional: clips you already have, one path per line, in order. When this has any "
                               "paths, they are joined right away and clip_path / index / total are ignored. Leave "
                               "it empty for the normal one-clip-per-run use."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def run(self, filename_prefix, add_180_LR_suffix, write_vr180_metadata, audio_bitrate_kbps,
            delete_clips_after_join, clip_path=None, index=None, total=None, join_these_files="", unique_id=None):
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
            key = f"node_{unique_id}" if unique_id is not None else filename_prefix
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
        if not listed:
            segments.save()
        log.info("Join Videos: %s", status)
        ui = _preview(path)
        ui["text"] = [status]
        return {"ui": ui, "result": (path, status)}
