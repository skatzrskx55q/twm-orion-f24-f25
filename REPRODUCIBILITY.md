# Reproducibility

1. Install the pinned Python dependencies using [QUICKSTART.md](QUICKSTART.md).
2. Verify the source SHA-256 manifest with `python verify_integrity.py`.
3. Run the frozen native check. The historical command is `python verify_release.py`.
4. Run `python run.py --keep ../twm-orion-f24-f25-repro demo` to retain outputs and compare them against [archived results](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/TWM_ORION_F25/results/SUMMARY.json). The direct native demo command is `python TWM_ORION_F24/code/api.py`.

## Training or calibration

The native guide lists the F24 and F25 benchmark scripts. Both variants reuse upstream models.

[original guide](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/README_START_HERE_RU.md) · [Original release guide](docs/REPRODUCTION.md) · [Release validation](validation/linux-cpu.md)
