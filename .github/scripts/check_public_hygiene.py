#!/usr/bin/env python3
"""Fail if tracked files contain absolute home paths or common secret patterns."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".pt", ".pth", ".npz", ".pyc"}
# Built from parts so this file does not match its own patterns.
HOME = re.compile(r"(?:/" + "home" + r"/|/" + "Users" + r"/)[A-Za-z0-9._-]+")
SECRETS = [
    ("aws-access-key", re.compile("AKIA" + r"[0-9A-Z]{16}")),
    ("github-pat", re.compile("ghp_" + r"[A-Za-z0-9]{36}")),
    ("github-fine-grained-pat", re.compile("github_pat_" + r"[A-Za-z0-9_]{20,}")),
    ("slack-token", re.compile("xox" + r"[baprs]-[A-Za-z0-9-]{10,}")),
    ("private-key", re.compile("BEGIN " + r"(?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY")),
    ("generic-api-assignment", re.compile(r"""(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]""")),
]


def tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    files = []
    for raw in out.split(b"\0"):
        if not raw:
            continue
        path = ROOT / raw.decode()
        if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file():
            continue
        files.append(path)
    return files


def main() -> int:
    hits = []
    for path in tracked_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for i, line in enumerate(text.splitlines(), 1):
            if HOME.search(line):
                hits.append(f"{rel}:{i}: absolute home path")
            for name, pat in SECRETS:
                if pat.search(line):
                    hits.append(f"{rel}:{i}: secret pattern {name}")
    if hits:
        print("public hygiene check failed:")
        print("\n".join(hits))
        return 1
    print("public hygiene check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
