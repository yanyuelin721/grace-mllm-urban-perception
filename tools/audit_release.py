#!/usr/bin/env python3
"""Fail when private artifacts or non-portable content enter the release tree."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".feather",
    ".npy", ".npz", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".ckpt",
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".svg", ".pdf",
}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".txt", ".json", ".cff", ".example", ""}
FORBIDDEN_DIRECTORIES = {"data", "datasets", "images", "inputs", "outputs", "results", "embeddings", "checkpoints"}


def main() -> int:
    issues: list[str] = []
    chinese = re.compile(r"[\u3400-\u9fff]")
    secret = re.compile(r"(?:sk-|api[_-]?key\s*[=:]\s*[\"'])[A-Za-z0-9_-]{16,}", re.IGNORECASE)
    home_fragments = ("/" + "Users" + "/", "/" + "home" + "/", "C:" + "\\" + "Users" + "\\")

    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts or "__pycache__" in relative.parts:
            continue
        if path.is_dir():
            if path.name.lower() in FORBIDDEN_DIRECTORIES:
                issues.append(f"Forbidden artifact directory: {relative}")
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            issues.append(f"Forbidden artifact file: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES or path.name == "audit_release.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            issues.append(f"Non-UTF-8 text file: {relative}")
            continue
        if chinese.search(text):
            issues.append(f"Chinese text found in English release: {relative}")
        if any(fragment in text for fragment in home_fragments):
            issues.append(f"Machine-specific absolute path found: {relative}")
        if secret.search(text):
            issues.append(f"Possible credential found: {relative}")

    if issues:
        print("Release audit failed:")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print("Release audit passed: no private artifacts, credentials, absolute home paths, or Chinese text found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

