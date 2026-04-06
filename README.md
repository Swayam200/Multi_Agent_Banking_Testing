# VITBAIH

This repository is for the AIH Community banking recommendation experiment.

We are comparing two approaches:

- Option 1: LLM-only baseline
- Option 2: ML + LLM hybrid system

Right now, this repo includes a working comparison prototype with:

- dataset validation and loading
- account-level aggregation
- Phase 1 heuristic baseline
- Phase 2 CatBoost proxy-model pipeline
- a Streamlit app to compare both side by side
- a report with the current experiment findings and the longer-term architecture plan

## Project Docs

- `PROJECT.md`
- `REQUIREMENTS.md`
- `ROADMAP.md`
- `STATE.md`
- `REPORT.md`

## Repository Structure

- `src/vitbaih/data/` for dataset schema and loading
- `src/vitbaih/features/` for account summaries and benchmark calculations
- `src/vitbaih/phase1/` for the baseline prompt and recommendation engine
- `src/vitbaih/phase2/` for feature engineering, proxy targets, CatBoost training, and ranking
- `scripts/` for summary and experiment run commands
- `tests/` for verification
- `app.py` for the Streamlit demo app

## Quick Start

```text
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
PYTHONPATH=src .venv/bin/streamlit run app.py
```

If port `8501` is already busy, you can run:

```text
PYTHONPATH=src .venv/bin/streamlit run app.py --server.port 8502
```

## CLI Usage

Generate account summaries from the dataset:

```text
.venv/bin/python scripts/generate_account_summaries.py --limit 5
```

Run the full Option 1 vs Option 2 comparison for one account:

```text
PYTHONPATH=src .venv/bin/python scripts/run_phase2_hybrid.py --account-id AC00013
```

## What The UI Shows

- the left side shows the LLM-only baseline
- the right side shows the hybrid ML + LLM result
- the lower sections show proxy-model metrics, engineered features, and the direct comparison
- you can test different accounts from the dataset using the sidebar

## GSD Workflow

If you want to continue using the GSD workflow in Codex, the next commands are:

```text
$gsd-help
$gsd-discuss-phase 1
$gsd-plan-phase 1
$gsd-execute-phase 1
$gsd-verify-work 1
```
