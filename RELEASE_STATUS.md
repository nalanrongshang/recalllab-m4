# Release status

## `v0.1.0-alpha`

This repository is publishable as a research prototype and portfolio piece.
It is deliberately described as a **review-first external memory locator**:

- stores cross-session source pointers, titles, original questions, and confirmed aliases;
- keeps projects isolated in SQLite;
- exposes provenance and reversible feedback;
- compares fixed baselines, lightweight learning, and experimental neural readers;
- includes frozen evaluation artifacts, a reproducibility check, a browser UI, and unit tests.

It does not claim to solve general long-term memory, verify the truth of a
source, decide whether an experience is universally useful, or inject memory
into an Agent automatically. The next product step is a host adapter for DSH
or another Agent runtime, not another ranking head.

## Release gate

The local release gate is complete when all of the following pass:

```powershell
python scripts/download_models.py
python -B -m studio.check
python -B -m unittest selective.test_reader studio.test_engine
python -B verify.py
```

The repository can be pushed to GitHub after a maintainer chooses the remote
repository name and confirms the third-party model terms. The source license
only covers the original code in this repository.
