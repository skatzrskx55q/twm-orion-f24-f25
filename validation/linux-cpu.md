# Release validation

Linux x86-64 CPU, CPython 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pytest 9.0.2.

| Command | Result | Log |
|---|---|---|
| `python verify_integrity.py` | PASS | Repository SHA-256 manifest |
| `python run.py check` | FAIL | [Native check](linux-cpu-check.log) |
| `python run.py demo` | PASS | [Native demo](linux-cpu-demo.log) |

The native exact JSON replay failed at F24 mixed_OOD, seed 811, episode 0. The checkpoint-backed F24 API smoke test passed.

The archival preparation logs remain alongside these results. The release audit ran the documented inference or benchmark paths and did not retrain all model weights. GPU, Windows and macOS were outside the verification scope.
