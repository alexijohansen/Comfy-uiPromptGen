"""Video List Loader and Join Videos: process a list of videos one run at a time, then join the results.

Typical use (workflows/mono_to_vr180_sbs_combined.json): Video List Loader -> depth -> Depth to VR180
Stereo -> Save VR180 Video (one clip per run) -> Join Videos. Each run holds only one clip in memory.
On the run of the last clip, Join Videos glues all the clips together into one video.
"""

from __future__ import annotations

import hashlib
import os

from ..comfy import VIDEO_CATEGORY, check_interrupted, log, output_dir
from ..core.counting import batch_position, take_number
from ..core.filenames import clean_name, display_path, unique_file_path
from ..core.video import VideoStream, inject_vr180_metadata
from ..core.video_join import SegmentList, join_videos, missing_files, parse_video_list
from .batch import WHEN_DONE
from .common import INT_MAX, AutoIncrementNode, auto_increment_input, frame_range_inputs
from .video import PromptGenBatchVideo, _preview

# ---- Video List Loader -----------------------------------------------------------------------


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
        except RuntimeError as e:
            raise RuntimeError(str(e).replace("files", "videos") + " (Video List Loader)") from e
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

def segment_list_file(filename_prefix: str, out: str) -> str:
    """Where the clips of one joined video are remembered (one file per filename_prefix)."""
    key = clean_name(filename_prefix) or "joined"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    readable = "".join(c if c.isalnum() else "_" for c in key)[-40:]
    return os.path.join(out, ".promptgen_join", f"{readable}_{digest}.json")


class PromptGenJoinVideos:
    DESCRIPTION = (
        "Collects the clip saved on each run (e.g. by Save VR180 Video) and, on the run of the last clip, joins "
        "them in list order into one video. The picture is copied as it is (fast, no quality loss); only the "
        "sound is re-encoded, with silence for clips that have none. Index 0 starts a new joined video. Re-running "
        "one clip later replaces it and joins again. All clips need the same resolution and encoder settings."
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
                "clip_path": ("STRING", {"forceInput": True,
                                         "tooltip": "The path output of Save VR180 Video (the clip of this run)."}),
                "index": ("INT", {"forceInput": True, "tooltip": "index from the Video List Loader."}),
                "total": ("INT", {"forceInput": True, "tooltip": "total from the Video List Loader."}),
                "filename_prefix": ("STRING", {"default": "vr180/joined",
                                               "tooltip": "Folder and/or prefix of the joined video inside the "
                                                          "output folder. Each prefix keeps its own list of clips."}),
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
        }

    def run(self, clip_path, index, total, filename_prefix, add_180_LR_suffix, write_vr180_metadata,
            audio_bitrate_kbps, delete_clips_after_join):
        out = output_dir() or os.getcwd()
        if not clip_path or not os.path.isfile(clip_path):
            raise FileNotFoundError(f"Clip not found: {clip_path!r}. Connect the path output of the save node.")
        segments = SegmentList.load(segment_list_file(filename_prefix, out))
        segments.add(int(index), int(total), os.path.abspath(clip_path))
        segments.save()

        missing = segments.missing()
        if missing:
            shown = ", ".join(str(i) for i in missing[:10]) + (" ..." if len(missing) > 10 else "")
            status = f"Clip {index + 1}/{total} saved. Waiting for clip(s) {shown} (0 is the first)."
            log.info("Join Videos: %s", status)
            return {"ui": {"text": [status]}, "result": ("", status)}

        ext = os.path.splitext(clip_path)[1].lower() or ".mp4"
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
        segments.save()
        log.info("Join Videos: %s", status)
        ui = _preview(path)
        ui["text"] = [status]
        return {"ui": ui, "result": (path, status)}
