# AIH Community Project - Multi-Agent Recommendation System

## Overview

This project is an experiment in AI system design for banking cross-sell recommendations.

Goal:

Recommend the right financial product to the right customer at the right time.

The experiment compares two architectures:

1. LLM-only pipeline
2. ML + LLM hybrid pipeline

The intended outcome is to demonstrate that a hybrid ML + LLM system is more accurate, consistent, explainable, and useful than an LLM-only baseline.

## Problem Statement

Relationship Managers currently rely on manual analysis or generic suggestions. This project will evaluate whether AI can generate more relevant and usable recommendations from raw bank transaction data.

## Strict Data Context

The system must use only the fields available in the Bank Transaction Dataset for Fraud Detection.

### Transaction-Level Fields

- `TransactionID`
- `AccountID`
- `TransactionAmount`
- `TransactionDate`
- `TransactionType`
- `MerchantID`

### Behavioral / Channel Fields

- `Channel`
- `DeviceID`
- `IP Address`

### Temporal Fields

- `PreviousTransactionDate`
- `TransactionDuration`

### Customer-Level Fields

- `CustomerAge`
- `CustomerOccupation`

### Risk Signals

- `LoginAttempts`
- `AccountBalance`

### Constraints

- No product labels exist in the dataset.
- No predefined spending categories exist.
- All insights must be derived from the raw fields above.
- The project must not invent unsupported features or external labels.
- If the source CSV contains extra columns outside this list, they must be ignored by the experiment.

## Architecture Options

### Option 1: LLM-Only Pipeline

Flow:

`Raw Transaction Data -> Aggregation -> LLM -> Insights + Recommendations`

Responsibilities:

- Pattern recognition
- Insight generation
- Recommendation logic
- Explanations

Known limitations:

- No statistical learning
- Sensitive to prompt design
- Inconsistent outputs
- Limited scalability

### Option 2: ML + LLM Pipeline

Flow:

`Raw Data -> Feature Engineering -> CatBoost -> Prediction Scores -> Ranking -> LLM Explanation Layer -> RM Dashboard`

Responsibilities:

- ML layer:
  - Learns patterns from engineered features
  - Produces probability scores
- LLM layer:
  - Explains model outputs
  - Produces RM-facing reasoning and pitch guidance

## Feature Engineering Scope for Option 2

Data should be grouped by `AccountID`.

### Transaction Features

- Mean transaction amount
- Max transaction amount
- Transaction count
- Debit / credit ratio

### Temporal Features

- Average time between transactions
- Recency / last transaction gap

### Channel Usage

- Percentage ATM
- Percentage Online
- Percentage Branch

### Risk Indicators

- Average login attempts
- Max login attempts
- Transaction duration patterns

### Financial Stability

- Average balance
- Balance volatility

### Demographics

- Customer age
- Customer occupation

## Proxy Targets

Because the dataset has no supervised product labels, the ML pipeline must use proxy targets such as:

- High-value customer
- High-activity customer
- Credit-worthiness proxy

These targets must be explicitly defined from available raw data and documented during implementation.

## Recommendation Logic

The recommendation layer is hybrid:

- Rule-based validity filtering
- ML scoring
- Ranking
- LLM-generated explanation

## Evaluation Goals

The experiment must compare both architectures on:

- Insight quality
- Recommendation relevance
- Consistency
- Explainability
- Practical usability for Relationship Managers

### Quantitative Metrics for ML Pipeline

- Accuracy
- Precision
- Recall
- AUC-ROC

### Business Evaluation

- Is the output actionable for an RM?
- Is the reasoning understandable?
- Is the recommendation practically useful?

## Development Priorities

### Phase 1

- Implement Option 1 (LLM-only)
- Demonstrate its limitations

### Phase 2

- Implement Option 2 (ML + LLM)
- Show improvement over the baseline

### Phase 3

- Add dashboard
- Add feedback loop for RM accept / reject outcomes

## Delivery Philosophy

This project is not only about building a recommendation system.

It is an experiment intended to prove:

`ML + LLM > LLM-only systems`

## Workflow Requirement

This repository should follow the Get Shit Done (GSD) workflow:

1. `gsd-new-project`
2. `gsd-discuss-phase`
3. `gsd-plan-phase`
4. `gsd-execute-phase`
5. `gsd-verify-work`
