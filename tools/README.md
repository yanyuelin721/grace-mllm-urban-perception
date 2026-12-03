# Repository checks

Run `python tools/audit_release.py` from the repository root to scan for research data files, credential patterns, absolute home-directory paths and Chinese characters in release text. The command prints the paths that match and returns a nonzero exit status if it finds any.
