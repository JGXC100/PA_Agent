# PA Agent

A Price Action trading assistant that analyzes K-line charts through a two-stage AI workflow (market diagnosis followed by trading decision).

## Language

**Stage 1 (Market Diagnosis)**:
The first analysis stage, producing market cycle, direction, bar-by-bar reading, and a gate verdict determining whether the market is actionable.
_Avoid_: Pre-analysis, diagnosis step

**Stage 2 (Trading Decision)**:
The second analysis stage, producing an actionable trade plan (order or no-order), risk/reward metrics, and forward expectations based on **Stage 1 (Market Diagnosis)**.
_Avoid_: Decision step, order stage

**Stage Adjudicator**:
The authority that transforms a raw model response for **Stage 1 (Market Diagnosis)** or **Stage 2 (Trading Decision)** into an accepted, rule-compliant stage outcome — encompassing structural repair, canonical normalization, rule adjudication, validation, and continuation retry with **Retry Cheat** enforcement.
_Avoid_: JsonValidator, validation pipeline, output parser

**Stage Diagnostic**:
A structured finding emitted by the **Stage Adjudicator** describing a single structural, schema, semantic, or rule failure, including whether it permits retry and how it is presented to the model and the user.
_Avoid_: Prefix error, raw invalid_fields string

**Retry Cheat**:
An unauthorized mutation of immutable market-thesis fields (such as direction, cycle position, or weakening a passing gate verdict) introduced by a model across a **Stage Adjudicator** retry attempt.
_Avoid_: Field drift, retry regression

**Provider Profile**:
The resolved capability and protocol description for the user's single configured OpenAI-compatible AI provider — governing thinking parameters, output token limits, temperature defaults, KV-prefix chaining, multi-turn reasoning-content replay, and status-bar display labeling.
_Avoid_: URL sniffer, gateway flags, provider quirks

**Record ID**:
The canonical identifier for a single analysis run, combining its local submission timestamp, trading symbol, and chart timeframe, used consistently to correlate the persisted analysis record with its post-analysis follow-up conversation.
_Avoid_: record basename, file stem, sidecar prefix

