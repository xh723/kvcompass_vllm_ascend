"""Set or verify the physical MemCache local service mode before launching AscendStore."""

import argparse
import os
import re
import stat
import tempfile
from pathlib import Path

STORAGE = "ock.mmc.local_service.storage.enabled"
DRAM = "ock.mmc.local_service.dram.size"
PROTOCOL = "ock.mmc.local_service.protocol"
DIR = "dir_store.base_path"
SETTING = re.compile(
    r"^[ \t]*(?P<key>[\w.-]+)[ \t]*=[ \t]*(?P<value>[^#;\r\n]*?)[ \t]*(?:[#;][^\r\n]*)?\r?$",
    re.MULTILINE,
)


def render(text, enabled, *, memory=None, protocol=None, directory=None, reuse_meta=False):
    """Edit exact active assignments only. Never activate a raw UBSIO disk configuration."""
    settings = {}
    for row in SETTING.finditer(text):
        key = row["key"]
        if enabled and key == "ubsio.disk.path" and row["value"]:
            raise ValueError("DirStore launcher refuses an active ubsio.disk.path; check the backend")
        if key.endswith("." + DIR):
            key = DIR
        settings.setdefault(key, []).append(row)

    def unique(key):
        rows = settings.get(key, [])
        if len(rows) != 1:
            raise ValueError(f"expected one active {key} assignment, found {len(rows)}")
        return rows[0]

    previous = unique(STORAGE)["value"].lower()
    if previous not in ("false", "true"):
        raise ValueError(f"{STORAGE} must be true or false")
    wanted = "true" if enabled else "false"
    if reuse_meta and previous != wanted:
        raise ValueError("switching storage mode requires RESTART_META=1")
    changes = {STORAGE: wanted}
    if memory is not None:
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", memory):
            raise ValueError("MEM_PER_NPU must be a number of GB")
        changes[DRAM] = memory + "GB"
    if protocol is not None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", protocol):
            raise ValueError("invalid PROTOCOL")
        changes[PROTOCOL] = protocol
    if enabled:
        if directory is not None:
            if (
                not directory.startswith("/")
                or ".." in directory.split("/")
                or any(ch in directory for ch in "\r\n#;")
                or len(Path(directory).parts) < 3
            ):
                raise ValueError("KV_DIR must be an absolute dedicated DirStore subdirectory")
            changes[DIR] = directory
        elif not unique(DIR)["value"]:
            raise ValueError(f"{DIR} must point to a dedicated DirStore directory")
    edits = [(unique(key).span("value"), value) for key, value in changes.items()]
    for (start, end), value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text


def configure(path, enabled, *, apply=False, **options):
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    updated = render(raw.decode("utf-8"), enabled, **options).encode("utf-8")
    if updated != raw:
        if not apply:
            raise ValueError(f"{path} does not match requested {STORAGE} or local service settings")
        info = path.stat()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                tmp.write(updated)
                tmp.close()
                if hasattr(os, "chown"):
                    os.chown(name, info.st_uid, info.st_gid)
                name.chmod(stat.S_IMODE(info.st_mode))
                os.replace(name, path)
            finally:
                name.unlink(missing_ok=True)
    if path.read_bytes() != updated:
        raise ValueError(f"{path} changed during storage verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--storage-enabled", choices=("0", "1"), required=True)
    parser.add_argument("--memory")
    parser.add_argument("--protocol")
    parser.add_argument("--directory")
    parser.add_argument("--reuse-meta", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    enabled = args.storage_enabled == "1"
    try:
        configure(
            args.config,
            enabled,
            apply=args.apply,
            memory=args.memory,
            protocol=args.protocol,
            directory=args.directory,
            reuse_meta=args.reuse_meta,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"MemCache {args.config} {STORAGE}={str(enabled).lower()} verified")


if __name__ == "__main__":
    main()
