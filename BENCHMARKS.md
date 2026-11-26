# Benchmarks

These metrics describe the original synthetic evaluation. Exact trajectory scores refer to each native protocol. Consult the source for definitions of endpoints, trajectories, seeds and held-out splits.

| Experiment | Result | Reference |
|---|---:|---|
| F25 high-amplitude OOD H90 | 93/96 NC4+F23 | 61/96 NC3+F23 · 54/96 NC4+F22 |
| F24 typed recombination | 23/72 | 25/72 control |

[archived results](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/TWM_ORION_F25/results/SUMMARY.json) · [additional results](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/TWM_ORION_F24/results/SUMMARY.json) · [original guide](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/README_START_HERE_RU.md)

## Release validation

The native exact JSON replay failed at F24 mixed_OOD, seed 811, episode 0. The checkpoint-backed F24 API smoke test passed. See [Linux CPU validation](validation/linux-cpu.md) and [known limitations](LIMITATIONS.md).
