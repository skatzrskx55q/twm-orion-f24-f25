# Model card — ORION F24–F25 — Hybrid Dynamics

## Intended use
Controlled synthetic world-dynamics research, reproduction, ablation and extensions. Not validated for real-world forecasts, production automation, robotics, financial or safety decisions.

## Design
Frozen NC4 discrete scorer + adaptive F23 continuous dynamics after 96 observed transitions, connected by a typed-to-continuous adapter.

## Evaluation
F25 high-amplitude OOD H90 93/96 vs NC3+F23 61/96 and NC4+F22 54/96; F24 typed recombination regressed 23/72 vs 25/72.

## Known limitations
No bidirectional coupling; fixed six entities and graph; gates F24/F25 rejected; not an accepted NC5.

## Data and weights
Uses frozen NC4 and F22/F23 weights from upstream archives. F24 and F25 add an adapter with no new weight training.

The original protocols define split, features and seeds. See the [release validation](../validation/linux-cpu.md).

## Technical entry points
[TWM_ORION_F24/code/api.py](../research/TWM_ORION_F24_F25_RESEARCH_CYCLE/TWM_ORION_F24/code/api.py) | [TWM_ORION_F24/code/hybrid.py](../research/TWM_ORION_F24_F25_RESEARCH_CYCLE/TWM_ORION_F24/code/hybrid.py) | [TWM_ORION_F25/code/hybrid_f25.py](../research/TWM_ORION_F24_F25_RESEARCH_CYCLE/TWM_ORION_F25/code/hybrid_f25.py) | [docs/TECHNICAL_REPORT_RU.md](../research/TWM_ORION_F24_F25_RESEARCH_CYCLE/docs/TECHNICAL_REPORT_RU.md)

## Evidence status
Historical status: Positive specialized stress; promotion rejected. Fresh selected check: PASS. See `../validation/current_check.log`. Only the documented research environment is evaluated; there is no warranty of generalization.
