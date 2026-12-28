"""Small, portable project and artifact bundles. No archive extraction."""

import base64
import re
from pathlib import Path

LIMIT = 8 * 1024 * 1024


def validate(files):
    if not isinstance(files, dict) or len(files) > 256:
        raise ValueError("expected at most 256 files")
    total = 0
    names = set()
    for name, contents in files.items():
        if (
            not isinstance(name, str)
            or len(name) > 240
            or not all(
                re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_. -]*", part) for part in name.split("/")
            )
        ):
            raise ValueError("invalid relative file name")
        if name.lower() in names or not isinstance(contents, str):
            raise ValueError("invalid or duplicate file")
        names.add(name.lower())
        total += len(base64.b64decode(contents, validate=True))
        if total > LIMIT:
            raise ValueError("bundle exceeds 8 MiB")
    if any(str(p) in names for name in names for p in Path(name).parents):
        raise ValueError("file and directory conflict")
    return files


def pack(root, project=False):
    files = {}
    total = 0
    for path in sorted(Path(root).rglob("*")):
        relative = path.relative_to(root)
        if project and any(
            p.startswith(".") or p in ("__pycache__", "venv", "outputs") for p in relative.parts
        ):
            continue
        if path.is_symlink():
            raise ValueError("symlinks are unsupported")
        if path.is_dir():
            continue
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("expected regular files")
        total += path.stat().st_size
        if total > LIMIT or len(files) >= 256:
            raise ValueError("bundle exceeds 8 MiB or 256 files")
        files[relative.as_posix()] = base64.b64encode(path.read_bytes()).decode()
    return validate(files)


def unpack(files, root):
    validate(files)
    root = Path(root)
    root.mkdir(mode=0o700, exist_ok=False)
    for name, contents in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(base64.b64decode(contents))
