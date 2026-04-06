# Requirements

## Objective

Build an experimental banking recommendation system that compares:

1. An LLM-only recommendation pipeline
2. A hybrid ML + LLM recommendation pipeline

The project must show whether the hybrid architecture produces better recommendations and explanations for Relationship Managers.

## Functional Requirements

### Data Handling

- The system must ingest the bank transaction dataset using only the fields listed in `PROJECT.md`.
- The system must support aggregation by `AccountID`.
- The system must derive all insights from raw transaction data without invented labels or categories.
- If extra columns are present in the raw CSV, the pipeline must ignore them unless the project documents are explicitly updated.

### Option 1: LLM-Only Baseline

- Aggregate account-level behavioral summaries from raw transactions.
- Generate RM-facing behavioral insights from aggregated features.
- Produce recommendation output and explanation using an LLM.
- Preserve the limitations of the baseline so it can be fairly compared with the hybrid system.

### Option 2: ML + LLM Hybrid

- Engineer account-level features from the allowed dataset columns.
- Define and document proxy targets using only allowed data.
- Train a CatBoost model as the primary ML model.
- Output prediction scores in the range `0-1`.
- Rank recommendation candidates using model scores and validity rules.
- Generate LLM-based explanations grounded in engineered features and model outputs.

### RM-Facing Outputs

- For each evaluated account, the system must be able to generate:
  - Behavioral summary
  - Recommendation rationale
  - Explainable reasoning
  - RM pitch strategy

### Experiment Comparison

- The project must support side-by-side comparison of Option 1 and Option 2.
- The comparison must evaluate quality, relevance, consistency, explainability, and RM usability.

## Non-Functional Requirements

- Explainability: every recommendation must be traceable to data-derived signals.
- Reproducibility: feature engineering and proxy target logic must be documented and repeatable.
- Constraint safety: the implementation must not rely on unavailable dataset fields.
- Extensibility: the design should allow later addition of dashboard and feedback-loop components.

## Data Constraints

- No product labels exist.
- No predefined merchant or spending categories exist.
- Recommendations cannot rely on supervised product-purchase history unless such labels are later added externally.
- Any product mapping used in implementation must be transparent and rule-documented.

## Scope by Phase

### Phase 1: MVP Baseline

- Repository setup
- Data ingestion and aggregation layer
- LLM-only recommendation flow
- Baseline evaluation notes

### Phase 2: Hybrid Model

- Feature engineering pipeline
- Proxy target engineering
- CatBoost training and scoring
- Ranking layer
- LLM explanation layer
- Quantitative and qualitative comparison against Phase 1

### Phase 3: Interface and Feedback

- RM dashboard
- Feedback capture
- Retraining-ready feedback storage design

## Out of Scope for Now

- Production deployment
- Real-time streaming inference
- Fraud detection modeling as the primary task
- Use of any hidden or external labels not documented in this repository

## Acceptance Criteria

- `PROJECT.md`, `REQUIREMENTS.md`, `ROADMAP.md`, and `STATE.md` exist and stay aligned.
- Phase 1 clearly demonstrates an LLM-only baseline and its limitations.
- Phase 2 clearly demonstrates a hybrid ML + LLM pipeline and its comparative improvement.
- All experimental claims are supported by either documented logic, evaluation metrics, or explicit qualitative assessment.
