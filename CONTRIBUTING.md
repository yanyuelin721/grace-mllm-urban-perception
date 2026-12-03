# Contributing

Run the unit tests and repository checks from the project root before submitting a pull request.

```bash
python -m unittest discover -s tests -v
python tools/audit_release.py
```

For changes to scoring or calibration, describe which outputs change and update the corresponding method or command documentation.
