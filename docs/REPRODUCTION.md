# Reproduction guide

1. Follow installation in [README](../README.md). CPU only was tested in the release preparation environment.
2. `python verify_integrity.py` checks the byte-level hashes of distributed source artifacts without ML dependencies.
3. `python run.py check` invokes: `python verify_release.py` in `research/TWM_ORION_F24_F25_RESEARCH_CYCLE`. Exit code is propagated, including failures.
4. `python run.py --keep ../experiment demo` invokes: `python TWM_ORION_F24/code/api.py`. The copied data and output remain in `../experiment`. Consult original README before long runs.
5. Training / extended experiment: `No new training in F24/F25; full benchmarks: bash TWM_ORION_F24/code/run_all.sh and bash TWM_ORION_F25/code/run_all.sh`. Execute in a separate copied tree, preserve originals, and read the historical protocol and unlock rules. Do not tune using the released EXAM labels. Bash commands may require Linux/WSL.

## Metric definitions
F25 high-amplitude OOD H90 93/96 vs NC3+F23 61/96 and NC4+F22 54/96; F24 typed recombination regressed 23/72 vs 25/72. Interpret H90/H16 and exact final state versus full trajectory using the native protocol, not as a shared benchmark. NLL is lower-is-better. Read the original source reports for the denominators and negative controls.

## Fresh preparation check
`PASS`. Raw log is in `../validation/current_check.log`. The current check is not full end-to-end retraining, and `demo` is a documented native entry point, not necessarily newly executed in full during preparation.
