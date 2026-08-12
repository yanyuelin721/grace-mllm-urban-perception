# Contributing

Contributions that improve portability, documentation, validation, and test
coverage are welcome.

1. Create a feature branch.
2. Keep private images, human ratings, model outputs, and experimental results
   outside the repository.
3. Run `python -m unittest discover -s tests -v`.
4. Run `python tools/audit_release.py`.
5. Open a pull request that describes the methodological effect of the change.

Changes to rubrics, prompts, feature definitions, gate equations, or default
parameters must explain whether they preserve or intentionally depart from the
method defined in `docs/METHODS.md`.
