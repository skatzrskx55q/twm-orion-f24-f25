# Architecture

Frozen NC4 discrete scorer + adaptive F23 continuous dynamics after 96 observed transitions, connected by a typed-to-continuous adapter.

```mermaid
flowchart TD
    A["Typed and continuous graph state"]
    B["NC4 effect selection and binding"]
    C["F23 dynamics conditioned on support"]
    D["Updated hybrid state"]
    A --> B --> C --> D
```

## Data and model state

Uses frozen NC4 and F22/F23 weights from upstream archives. F24 and F25 add an adapter with no new weight training.

## Implementation

[original guide](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/README_START_HERE_RU.md) · [archived results](research/TWM_ORION_F24_F25_RESEARCH_CYCLE/TWM_ORION_F25/results/SUMMARY.json) · [Model card](docs/MODEL_CARD.md)

`release.json` identifies the native directory and the exact commands executed by the launcher. The source tree contains the implementation, synthetic data or generators, historical protocols and experiment logs.
