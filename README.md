# BioEmu Variant Effects

Do BioEmu structural ensembles add information beyond sequence models such as
AlphaMissense and ESM-1v when interpreting missense variants?

*GenAI in Biomedicine, Carnegie Mellon University, Fall 2026*

## Team

| Name | Role |
|---|---|
| Akshara Nadayanur Sathis Kanna | Sampling and diagnostics |
| Anjana Ramachandran | Data and sequence baselines |
| En Zheng | Ensemble features and mechanism |

## Repository

| Folder | Owner | Contents |
|---|---|---|
| [`sampling/`](sampling/README.md) | Akshara | BioEmu setup on Bridges-2, sampling pipeline, cost measurements, MSA-reuse test |
| [`baselines/`](baselines/README.md) | Anjana | Variant curation, contamination audit, protein-level splits, AlphaMissense/ESM-1v baselines, gate stats, evaluation |

## Data

Ensembles are not stored in git. They live on Bridges-2 in
`/ocean/projects/cis260266p/nadayanu/bioemu/ensembles/`, one folder per variant, with a
`manifest.csv` listing what has finished.
