"""Joining finished clips into one video, and the video list used to process clips one run at a time.

join_videos copies the video of every clip as it is (no re-encoding, so it is fast and loses nothing) and
re-encodes only the sound into one continuous track. Clips without sound get silence, so the picture and
the sound stay in step.

SegmentList remembers on disk which clip each run saved, so the last run can join them all, even after
ComfyUI was restarted half way.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .video import AUDIO_CODECS, _resample, read_audio

# ---- the list of videos ----------------------------------------------------------------------


@dataclass
class ListEntry:
    path: str
    start_frame: int | None = None  # None = use the node's start_frame
    max_frames: int | None = None   # None = use the node's max_frames
    in_time: float | None = None    # seconds; set with the player's 'Set in' button
    out_time: float | None = None   # seconds; set with the player's 'Set out' button

    @property
    def name(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]

    @property
    def has_times(self) -> bool:
        return self.in_time is not None or self.out_time is not None

    def frame_range(self, fps: float, start_frame: int = 0, max_frames: int = 0) -> tuple[int, int]:
        """(start_frame, max_frames) to load. in / out times win over the line's frame numbers, which win
        over the node's values (passed in)."""
        start = start_frame if self.start_frame is None else self.start_frame
        count = max_frames if self.max_frames is None else self.max_frames
        if self.in_time is not None:
            start = int(round(self.in_time * fps))
        if self.out_time is not None:
            end = int(round(self.out_time * fps))
            if end <= start:
                raise ValueError(f"{os.path.basename(self.path)}: out ({format_time(self.out_time)}) must be after "
                                 f"in ({format_time(start / fps)}).")
            count = end - start
        return start, count


def parse_time(text: str) -> float:
    """Seconds from '75.5', '1:15.5' or '0:01:15.5'. Raises ValueError."""
    parts = str(text).strip().rstrip("s").split(":")
    if not 1 <= len(parts) <= 3 or any(p.strip() == "" for p in parts):
        raise ValueError(f"'{text}' is not a time")
    seconds = 0.0
    for part in parts:
        value = float(part)
        if value < 0 or value != value or value == float("inf"):
            raise ValueError(f"'{text}' is not a time")
        seconds = seconds * 60 + value
    return seconds


def format_time(seconds: float) -> str:
    """'1:15.500' (or '1:02:03.040' past an hour), as the player writes times."""
    ms = int(round(seconds * 1000))
    h, rest = divmod(ms, 3600_000)
    m, rest = divmod(rest, 60_000)
    s = rest / 1000
    return f"{h}:{m:02}:{s:06.3f}" if h else f"{m}:{s:06.3f}"


def _clean_path(text: str) -> str:
    # "Copy as path" in Windows Explorer adds quotes.
    return os.path.expanduser(text.strip().strip('"').strip("'").strip())


def resolve_list_path(text: str, output_dir: str | None) -> str:
    """Full path of a path as written in the list (quotes removed; relative = inside output_dir)."""
    path = _clean_path(text)
    if not path:
        raise ValueError("No path.")
    if not os.path.isabs(path) and output_dir is not None:
        path = os.path.join(output_dir, path)
    return os.path.abspath(path)


def parse_video_list(text: str, output_dir: str | None) -> list[ListEntry]:
    """One video per line: 'path', optionally followed by '| start_frame | max_frames' and/or
    '| in 0:05.200 | out 1:02.000' (seconds or m:ss.mmm; the frame at 'out' is not included).

    Empty lines and lines starting with # are skipped. A relative path is taken inside output_dir.
    Raises ValueError for a line it can't read.
    """
    entries = []
    for number, line in enumerate(str(text).splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        try:
            entry = ListEntry(resolve_list_path(parts[0], output_dir))
        except ValueError:
            raise ValueError(f"Line {number} has no path.") from None
        numbers = []
        for part in parts[1:]:
            key, _, value = part.partition(" ")
            if key.lower() in ("in", "out"):
                try:
                    seconds = parse_time(value)
                except ValueError:
                    raise ValueError(f"Line {number}: '{value.strip()}' is not a time. Use seconds (75.5) or "
                                     f"m:ss (1:15.5).") from None
                setattr(entry, f"{key.lower()}_time", seconds)
                continue
            if len(numbers) == 2:
                raise ValueError(f"Line {number}: use 'path | start_frame | max_frames' and/or "
                                 f"'path | in m:ss | out m:ss' (got '{line}').")
            if part == "":
                numbers.append(None)
                continue
            try:
                value = int(part)
            except ValueError:
                raise ValueError(f"Line {number}: '{part}' is not a whole number of frames "
                                 f"(or write 'in 1:05' / 'out 1:30').") from None
            if value < 0:
                raise ValueError(f"Line {number}: frame numbers can't be negative ({value}).")
            numbers.append(value)
        numbers += [None] * (2 - len(numbers))
        entry.start_frame, entry.max_frames = numbers
        if entry.in_time is not None and entry.out_time is not None and entry.out_time <= entry.in_time:
            raise ValueError(f"Line {number}: out ({format_time(entry.out_time)}) must be after in "
                             f"({format_time(entry.in_time)}).")
        entries.append(entry)
    return entries


def unique_names(entries: list[ListEntry]) -> list[str]:
    """A name for each entry's output file, different for every line of the list.

    Videos with the same file name in different folders (Shot010/001.mp4, Shot020/001.mp4) get their folder
    name in front (Shot010_001, Shot020_001), so their clips don't end up as 001 and 001_2. The same video
    listed twice gets _2, _3 ...
    """
    counts: dict[str, int] = {}
    for e in entries:
        counts[e.name.lower()] = counts.get(e.name.lower(), 0) + 1
    names, used = [], set()
    for e in entries:
        name = e.name
        if counts[name.lower()] > 1:
            folder = os.path.basename(os.path.dirname(os.path.abspath(e.path)))
            name = f"{folder}_{name}" if folder else name
        base, n = name, 2
        while name.lower() in used:
            name, n = f"{base}_{n}", n + 1
        used.add(name.lower())
        names.append(name)
    return names


def missing_files(entries: list[ListEntry]) -> list[str]:
    return [e.path for e in entries if not os.path.isfile(e.path)]


# ---- remembering the clips of one job ---------------------------------------------------------

@dataclass
class SegmentList:
    """The clips saved so far for one joined video: {index: path}, out of total."""

    file: str
    total: int = 0
    segments: dict[int, str] = field(default_factory=dict)
    joined: str = ""  # path of the last joined video

    @classmethod
    def load(cls, file: str) -> "SegmentList":
        try:
            with open(file, encoding="utf-8") as f:
                data = json.load(f)
            return cls(file, int(data.get("total", 0)), {int(k): v for k, v in data.get("segments", {}).items()},
                       data.get("joined", ""))
        except (OSError, ValueError, TypeError, AttributeError):
            return cls(file)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.file), exist_ok=True)
        tmp = self.file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"total": self.total, "segments": {str(k): v for k, v in sorted(self.segments.items())},
                       "joined": self.joined}, f, indent=1)
        os.replace(tmp, self.file)

    def add(self, index: int, total: int, path: str) -> None:
        """Record the clip for index. Index 0, or a different total, starts a new list."""
        if total < 1:
            raise ValueError(f"total must be at least 1 (got {total}).")
        if not 0 <= index < total:
            raise ValueError(f"index {index} is outside 0..{total - 1}.")
        if index == 0 or total != self.total:
            self.segments, self.joined = {}, ""
        self.total = total
        self.segments[index] = path

    def missing(self) -> list[int]:
        """Indexes not saved yet (or whose file has gone)."""
        return [i for i in range(self.total) if not os.path.isfile(self.segments.get(i, ""))]

    def paths(self) -> list[str]:
        return [self.segments[i] for i in range(self.total)]


# ---- joining ---------------------------------------------------------------------------------

@dataclass
class ClipInfo:
    path: str
    codec: str
    width: int
    height: int
    pix_fmt: str
    start: Fraction      # first video timestamp, seconds
    duration: Fraction   # seconds of video
    has_audio: bool


def probe_clip(path: str) -> ClipInfo:
    """Video format and exact length of a clip (reads the packets, decodes nothing)."""
    import av

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        tb = stream.time_base
        first, end, frames = None, None, 0
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            frames += 1
            first = packet.pts if first is None else min(first, packet.pts)
            stop = packet.pts + (packet.duration or 0)
            end = stop if end is None else max(end, stop)
        if not frames:
            raise ValueError(f"No video frames in {path}")
        ctx = stream.codec_context
        has_audio = any(s.codec_context is not None for s in container.streams.audio)
        return ClipInfo(path, ctx.name, ctx.width, ctx.height, str(ctx.pix_fmt), Fraction(first) * tb,
                        Fraction(end - first) * tb, has_audio)


def check_compatible(clips: list[ClipInfo]) -> None:
    """Raise ValueError if the clips can't be joined without re-encoding the picture."""
    first = clips[0]
    for clip in clips[1:]:
        for what, a, b in (("codec", first.codec, clip.codec), ("size", (first.width, first.height),
                                                                 (clip.width, clip.height)),
                           ("pixel format", first.pix_fmt, clip.pix_fmt)):
            if a != b:
                raise ValueError(
                    f"Can't join {os.path.basename(clip.path)}: its {what} is {b}, but "
                    f"{os.path.basename(first.path)} has {a}. Save every clip with the same settings "
                    f"(resolution, codec and pixel format).")


# encoder of a clip's sound -> encoder for the joined sound
_AUDIO_ENCODERS = {"aac": "aac", "alac": "alac", "flac": "flac", "pcm_s16le": "pcm_s16le",
                   "pcm_s24le": "pcm_s24le", "opus": "libopus", "libopus": "libopus"}


def _audio_codec_of(path: str) -> str | None:
    import av

    with av.open(path) as container:
        for s in container.streams.audio:
            if s.codec_context is not None:
                return s.codec_context.name
    return None


def _pick_audio_codec(paths: list[str], container: str) -> str:
    """The sound codec of the first clip that has sound, if it fits the container; else aac."""
    for path in paths:
        name = _audio_codec_of(path)
        if name:
            encoder = _AUDIO_ENCODERS.get(name, "aac")
            allowed = next((c for e, c in AUDIO_CODECS.values() if e == encoder), ())
            return encoder if container in allowed else "aac"
    return "aac"


def _add_stream_like(output, template):
    try:
        return output.add_stream_from_template(template)  # PyAV 13+
    except AttributeError:
        return output.add_stream(template=template)


def _write_audio(output, clips: list[ClipInfo], codec: str, bitrate_kbps: int) -> None:
    """One sound track for all clips, each clip's sound fitted to its video's length."""
    import av

    tracks = [read_audio(c.path) if c.has_audio else (None, 0) for c in clips]
    rate = next((r for a, r in tracks if a is not None), 48000)
    if codec == "libopus" and rate not in (8000, 12000, 16000, 24000, 48000):
        rate = 48000
    channels = max((a.shape[0] for a, _ in tracks if a is not None), default=2)
    layout = "stereo" if channels == 2 else "mono"
    stream = output.add_stream(codec, rate=rate)
    stream.layout = layout
    if codec in ("aac", "libopus"):
        stream.bit_rate = bitrate_kbps * 1000

    pts, step = 0, 4096
    for i, clip in enumerate(clips):
        audio, clip_rate = tracks[i]
        tracks[i] = (None, 0)  # free the sound as we go
        samples = int(round(clip.duration * rate))
        if audio is None:
            audio = np.zeros((channels, samples), np.float32)
        else:
            if clip_rate != rate:
                audio = _resample(audio, clip_rate, rate)
            if audio.shape[0] < channels:
                audio = np.repeat(audio, channels, axis=0)
            audio = audio[:channels, :samples]
            if audio.shape[1] < samples:
                audio = np.pad(audio, ((0, 0), (0, samples - audio.shape[1])))
        audio = np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)
        for start in range(0, samples, step):
            frame = av.AudioFrame.from_ndarray(audio[:, start:start + step], format="fltp", layout=layout)
            frame.sample_rate = rate
            frame.pts = pts
            pts += frame.samples
            for packet in stream.encode(frame):
                output.mux(packet)
    for packet in stream.encode(None):
        output.mux(packet)


def join_videos(paths: list[str], out_path: str, audio_bitrate_kbps: int = 320,
                check_interrupted=None) -> list[ClipInfo]:
    """Join the clips in order into out_path (a new file). The picture is copied as it is.

    All clips must have the same video codec, size and pixel format (true for clips saved by the same
    save node). Their frame rates may differ. Returns the clips' info.
    """
    import av

    if not paths:
        raise ValueError("No clips to join.")
    clips = [probe_clip(p) for p in paths]
    check_compatible(clips)
    container = os.path.splitext(out_path)[1].lstrip(".").lower() or "mp4"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    output = av.open(out_path, mode="w")
    try:
        with av.open(clips[0].path) as first:
            source = first.streams.video[0]
            video_out = _add_stream_like(output, source)
            if clips[0].codec == "hevc" and container in ("mp4", "mov"):
                video_out.codec_tag = "hvc1"  # what Apple players and most headsets expect
            for key, value in source.metadata.items():
                if key in ("stereo_mode",):  # mkv side-by-side flag
                    video_out.metadata[key] = value
        if any(c.has_audio for c in clips):
            _write_audio(output, clips, _pick_audio_codec(paths, container), audio_bitrate_kbps)

        offset = Fraction(0)  # where the current clip starts in the joined video, seconds
        last_dts = None       # in seconds, to keep timestamps strictly increasing across clips
        for clip in clips:
            if check_interrupted:
                check_interrupted()
            with av.open(clip.path) as source_file:
                stream = source_file.streams.video[0]
                tb = stream.time_base
                shift = None
                for packet in source_file.demux(stream):
                    if packet.dts is None:  # the empty packet at the end
                        continue
                    if shift is None:
                        shift = int(round((offset - clip.start) / tb))
                        if last_dts is not None and Fraction(packet.dts + shift) * tb <= last_dts:
                            shift += int((last_dts - Fraction(packet.dts + shift) * tb) / tb) + 1
                    packet.dts += shift
                    if packet.pts is not None:
                        packet.pts += shift
                    last_dts = Fraction(packet.dts) * tb
                    packet.stream = video_out
                    output.mux(packet)
            offset += clip.duration
    except BaseException:
        output.close()
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
    output.close()
    return clips
