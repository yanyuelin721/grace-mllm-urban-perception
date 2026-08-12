# Repository Tools

`audit_release.py` checks the repository for private artifacts, credentials,
machine-specific home paths, binary result files, and non-English text.

Run it before every public push:

```bash
python tools/audit_release.py
```

