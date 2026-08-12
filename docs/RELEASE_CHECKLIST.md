# GitHub Release Checklist

Before making the repository public:

1. Confirm the contributor entry in `CITATION.cff`.
2. Add the repository URL and release identifier when available.
3. Confirm that MIT is the intended code and rubric license.
4. Run `python -m unittest discover -s tests -v`.
5. Run `python tools/audit_release.py`.
6. Inspect `git status` and verify that no ignored private artifact was force-added.
7. Create the GitHub repository without adding a second README, license, or `.gitignore`.
8. Push this folder as the repository root.

Recommended repository description:

> Rubric-guided MLLM streetscape perception scoring and human-anchored GRACE calibration.

Recommended topics:

```text
urban-perception, street-view-imagery, multimodal-llm, human-in-the-loop,
calibration, dinov2, reproducible-research
```
