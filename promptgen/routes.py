"""Web routes used by the frontend scripts in js/."""

from __future__ import annotations

import os

from .comfy import output_dir
from .core.counting import reset_counter
from .core.settings import SETTINGS_EXTENSIONS
from .core.textfiles import IMAGE_EXTENSIONS, TEXT_EXTENSIONS, list_files, resolve_folder
from .core.video import VIDEO_EXTENSIONS, VideoStream
from .core.video_join import resolve_list_path

# How video files are labelled for the browser's player. .mov is nearly always H.264/H.265 in an MP4-like box,
# which browsers play when told it is video/mp4.
PLAYER_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm",
                ".mkv": "video/webm", ".avi": "video/x-msvideo"}

KINDS = {"text": TEXT_EXTENSIONS, "images": IMAGE_EXTENSIONS, "videos": VIDEO_EXTENSIONS,
         "settings": SETTINGS_EXTENSIONS}

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:  # outside ComfyUI
    PromptServer = None

if PromptServer is not None:

    @PromptServer.instance.routes.get("/promptgen/count_files")
    async def count_files(request):
        """How many files are in ?folder=...&kind=text|images|videos|settings (used by the 'Queue all' buttons)."""
        try:
            extensions = KINDS.get(request.query.get("kind", "text"), TEXT_EXTENSIONS)
            path = resolve_folder(request.query.get("folder", ""), output_dir())
            return web.json_response({"total": len(list_files(path, extensions)), "folder": path})
        except (OSError, ValueError) as e:
            return web.json_response({"error": str(e)}, status=400)

    @PromptServer.instance.routes.get("/promptgen/reset_counter")
    async def reset_counter_route(request):
        """Forget a node's auto-increment count (used by 'Render & join all videos' to start at the first video)."""
        reset_counter((request.query.get("kind", ""), request.query.get("node", "")))
        return web.json_response({"ok": True})

    def _video_path(request) -> str:
        """The video named by ?path=... (as written in the Video List Loader). Only video files are served."""
        path = resolve_list_path(request.query.get("path", ""), output_dir())
        if not path.lower().endswith(VIDEO_EXTENSIONS):
            raise ValueError(f"Not a video file: {path}")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")
        return path

    @PromptServer.instance.routes.get("/promptgen/video_file")
    async def video_file(request):
        """The video itself, for the player on the Video List Loader (supports seeking)."""
        try:
            path = _video_path(request)
        except (OSError, ValueError) as e:
            return web.json_response({"error": str(e)}, status=404)
        ext = os.path.splitext(path)[1].lower()
        return web.FileResponse(path, headers={"Content-Type": PLAYER_TYPES.get(ext, "application/octet-stream")})

    @PromptServer.instance.routes.get("/promptgen/video_info")
    async def video_info(request):
        """fps and length of a video, so the player can step and count in frames."""
        try:
            path = _video_path(request)
            stream = VideoStream(path)
            return web.json_response({"fps": stream.fps, "frames": stream.total_frames, "path": path})
        except Exception as e:  # noqa: BLE001  (any decoding problem is reported to the player)
            return web.json_response({"error": str(e)}, status=400)
