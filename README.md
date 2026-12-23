# Acoustic contact triage

[![tests](https://github.com/MichaelForsyth2000/acoustic-contact-triage/actions/workflows/tests.yml/badge.svg)](https://github.com/MichaelForsyth2000/acoustic-contact-triage/actions/workflows/tests.yml)

An operator aid that listens to underwater vessel noise, suggests a vessel type, says when it is unsure, and ranks contacts for a human to review. Work in progress.

## Data

Ship recordings come from [UniqueShip](https://zenodo.org/records/24511980) (Hashemi, Stout, Hoogs and Parham, 2026), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original audio is from Ocean Networks Canada. The recordings are not stored in this repo. To download the classes used here (about 7.5 GB), run:

    python3 scripts/download_data.py
