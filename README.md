# ORION F24–F25 — Hybrid Dynamics

[Русский](README_RU.md) · [Model card](MODEL_CARD.md) · [Releases](https://github.com/skatzrskx55q/twm-orion-f24-f25/releases/tag/v0.1.0-research)

> Research prerelease · 0.1.0-research · **Positive specialized stress; promotion rejected**

## Overview

Frozen NC4 discrete scorer + adaptive F23 continuous dynamics after 96 observed transitions, connected by a typed-to-continuous adapter.

This release studies action-conditioned transitions in structured synthetic worlds. It predicts changes to the represented world state from the evidence specified by the native protocol. It can be used for controlled ablations and replication of transition or rollout experiments.

## Architecture

```mermaid
flowchart TD
    A["Typed and continuous graph state"]
    B["NC4 effect selection and binding"]
    C["F23 dynamics conditioned on support"]
    D["Updated hybrid state"]
    A --> B --> C --> D
```

Full implementation and data flow are linked in [ARCHITECTURE.md](ARCHITECTURE.md).

## Historical benchmarks

Results come from the archived synthetic protocol. The [full benchmark record](BENCHMARKS.md) links the underlying artifacts.

| Experiment | Result | Reference |
|---|---:|---|
| F25 high-amplitude OOD H90 | 93/96 NC4+F23 | 61/96 NC3+F23 · 54/96 NC4+F22 |
| F24 typed recombination | 23/72 | 25/72 control |

## Quick start

Linux x86-64 CPU, Python 3.13, and at least 2 GiB working space plus dependency space. [Installation and ZIP instructions](QUICKSTART.md).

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

Runs one native API prediction and checks the synthetic graph output and support-order invariance.

## Training and reproduction

The native guide lists the F24 and F25 benchmark scripts. Both variants reuse upstream models.

[Original guide](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/README_START_HERE_RU.md) · [Reproduction guide](docs/REPRODUCTION.md)

## Data and repository layout

Uses frozen NC4 and F22/F23 weights from upstream archives. F24 and F25 add an adapter with no new weight training.

Archived data, source, checkpoints and metrics are inside `research/`. The root launcher copies the native tree before execution. `research_manifest.json` lists original SHA-256 hashes and `validation/` contains archived and release-time checks.

## Validation and limitations

`check` **FAIL** · `demo` **PASS**. The native exact JSON replay failed at F24 mixed_OOD, seed 811, episode 0. The checkpoint-backed F24 API smoke test passed. [Logs and environment](validation/linux-cpu.md).

No bidirectional coupling; fixed six entities and graph; gates F24/F25 rejected; not an accepted NC5.

## TWM Research Series

[twm-orion-nc4](https://github.com/skatzrskx55q/twm-orion-nc4) · [twm-orion-f22-f23](https://github.com/skatzrskx55q/twm-orion-f22-f23) · [Series index](SERIES.md)

## License and citation

TWM-owned material uses [MIT](LICENSE). [Licensing and attribution](LICENSE_NOTICE.md) records source notices. Cite the research release with [CITATION.cff](CITATION.cff) and identify the archived benchmark and seed used.
