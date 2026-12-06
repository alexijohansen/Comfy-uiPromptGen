"""Finding and reading the files used by the loader nodes (text and images)."""

from __future__ import annotations

import errno
import os

TEXT_EXTENSIONS = (".txt",)
MAX_TEXT_FILE_BYTES = 10 * 1024 * 1024  # a prompt file is a few KB; refuse e.g. a huge log by mistake
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")


class MissingFileError(FileNotFoundError):
    """A file that isn't there. path is the full path that was looked for."""

    def __init__(self, path: str):
        super().__init__(f"File not found: {path}")
        self.path = path


def resolve_folder(folder: str, output_dir: str | None) -> str:
    """Absolute path of folder. A relative folder is taken inside output_dir."""
    folder = os.path.expanduser(str(folder).strip().strip('"'))
    if not os.path.isabs(folder) and output_dir is not None:
        folder = os.path.join(output_dir, folder)
    return os.path.abspath(folder)


# Names that are never real files to load: macOS resource forks ("._photo.png") and Office lock files.
JUNK_PREFIXES = ("._", "~$")

# OS errors that usually mean the disk or its connection is the problem, not the file's contents.
_DRIVE_ERRNOS = {errno.EINVAL, errno.EIO, errno.ENXIO, errno.ENODEV, errno.ETIMEDOUT,
                 getattr(errno, "ESTALE", errno.EIO)}


def folder_unreachable_message(folder: str) -> str:
    return (f"Folder not found or not reachable: {folder}. If it is on an external, network or cloud drive, "
            f"check that the drive is connected and working.")


def list_files(folder: str, extensions: tuple[str, ...]) -> list[str]:
    """Names of the files directly in folder with one of the extensions, sorted by name (case-insensitive).

    Junk such as macOS "._name.png" files and sub-folders named like files are left out. A folder that is
    missing or can't be read (e.g. a disconnected or failing drive) raises FileNotFoundError with a clear message.
    """
    if not os.path.isdir(folder):
        raise FileNotFoundError(folder_unreachable_message(folder))
    try:
        entries = os.listdir(folder)
    except OSError as e:
        raise FileNotFoundError(f"{folder_unreachable_message(folder)} ({explain_error(e)})") from e
    names = [f for f in entries
             if f.lower().endswith(extensions) and not f.startswith(JUNK_PREFIXES)
             and _is_file(os.path.join(folder, f))]
    return sorted(names, key=str.lower)


def _is_file(path: str) -> bool:
    try:
        return os.path.isfile(path)
    except (OSError, ValueError):  # ValueError: e.g. an embedded null character
        return False


def explain_error(e: BaseException) -> str:
    """One readable line saying why a file could not be loaded."""
    if isinstance(e, OSError) and e.errno is not None:
        reason = e.strerror or str(e)
        text = f"{reason} (errno {e.errno})"
        if e.errno in _DRIVE_ERRNOS:
            text += (". The drive may be failing or disconnected, or the file may be a cloud-only placeholder "
                     "(OneDrive / Dropbox) that isn't downloaded, or locked by another program")
        return text
    message = str(e).strip() or "no details"
    return f"{type(e).__name__}: {message}"


def folder_fingerprint(folder: str, extensions: tuple[str, ...] = TEXT_EXTENSIONS) -> str:
    """Changes whenever a matching file in folder is added, removed or edited."""
    try:
        files = list_files(folder, extensions)
        return str([(f, os.path.getmtime(os.path.join(folder, f))) for f in files])
    except OSError as e:
        return str(e)


def read_text_file(path: str) -> str:
    size = os.path.getsize(path)
    if size > MAX_TEXT_FILE_BYTES:
        raise ValueError(f"{path} is {size // (1024 * 1024)} MB, too big for a prompt file (limit 10 MB).")
    with open(path, "r", encoding="utf-8-sig") as f:
        return f.read().strip()


def resolve_file(folder: str, filename: str, output_dir: str | None,
                 extensions: tuple[str, ...] = ()) -> str:
    """Absolute path of filename inside folder (a relative folder is inside output_dir).

    A filename that is already a full path ignores folder. If the file is not found and filename has
    none of the extensions, each extension is tried in turn ('prompt_0001' finds 'prompt_0001.txt').
    Raises MissingFileError (a FileNotFoundError) whose .path is the path it looked for.
    """
    filename = str(filename).strip().strip('"')
    if not filename:
        raise ValueError("No filename given.")
    filename = os.path.expanduser(filename)
    base = filename if os.path.isabs(filename) else os.path.join(resolve_folder(folder, output_dir), filename)
    path = os.path.abspath(base)
    if os.path.isfile(path):
        return path
    if not path.lower().endswith(extensions):
        for ext in extensions:
            if os.path.isfile(path + ext):
                return path + ext
    raise MissingFileError(path)


def file_fingerprint(path: str) -> str:
    """Changes whenever the file is edited, replaced or removed."""
    try:
        st = os.stat(path)
        return f"{path}|{st.st_mtime_ns}|{st.st_size}"
    except OSError as e:
        return str(e)
