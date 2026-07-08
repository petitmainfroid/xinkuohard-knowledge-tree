# Knowledge-Tree Harness Design

## Problem

The current generation pipeline loses many candidates because questions are not closed enough or omit critical parameters. The two largest observed quality failures are:

- `non_open_endedness_score=0`
- `parameter_completeness_score=0`

The knowledge-tree module is designed to reduce these failures before the existing quality review and difficulty filtering stages.

## Proposed Flow

```mermaid
flowchart TD
    A["Seed question / error type / role template"] --> B["Retrieve knowledge cards"]
    B --> C["Generate candidate question"]
    C --> D["Reflection repair for closure and parameters"]
    D --> E["DeepSeek v4 Flash knowledge validation"]
    E --> F["Existing answer verification"]
    F --> G["Existing quality review"]
    G --> H["Existing difficulty filtering"]
```

## Core Contract

A knowledge card must tell the generator and validator:

- what rule or calculation applies;
- which parameters must be present;
- which exceptions can change the answer;
- how the answer should be derived;
- what constraints make a generated question closed and verifiable.

## DeepSeek v4 Flash Usage

DeepSeek v4 Flash should receive:

1. the generated question;
2. the proposed answer key, if available;
3. the retrieved knowledge cards;
4. a strict judging rubric.

It should return structured JSON with:

- `accepted`: boolean;
- `failure_reasons`: array of short reason codes;
- `missing_parameters`: array;
- `conflicting_rules`: array;
- `repair_suggestion`: short text for the reflection stage.

The validator must be instructed to use only the supplied knowledge cards as the verification standard.
