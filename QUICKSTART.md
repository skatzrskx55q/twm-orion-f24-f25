# Quick start

Use a Linux x86-64 CPU environment and Python 3.13 (verified with 3.13.5). Allow at least 2 GiB of working space for the extracted repository and run copies, plus Python and dependency space. The commands run without service credentials.

```bash
git clone https://github.com/skatzrskx55q/twm-orion-f24-f25.git
cd twm-orion-f24-f25
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-orion-f24-f25-demo demo
```

Use a fresh path in `--keep` to preserve results. You can also extract the separately attached [research ZIP](https://github.com/skatzrskx55q/twm-orion-f24-f25/releases/tag/v0.1.0-research) and start at virtual environment setup.

Runs one native API prediction and checks the synthetic graph output and support-order invariance.

The native exact JSON replay failed at F24 mixed_OOD, seed 811, episode 0. The checkpoint-backed F24 API smoke test passed. See [the validation record](validation/linux-cpu.md) and [original guide](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/README_START_HERE_RU.md).
