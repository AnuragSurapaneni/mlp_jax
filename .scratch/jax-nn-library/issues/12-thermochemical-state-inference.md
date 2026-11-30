# 12: Retrieve schema-defined thermochemical outputs

**What to build:** Train and export a clearly synthetic thermochemical example that returns named state quantities under an explicit schema and closure, with configurable constraints and violation metrics.

**Blocked by:** 10: Export the complete conditions-to-field pipeline.

**Status:** resolved

- [x] The schema declares quantities, units, fixed species ordering, and supplied/predicted/derived roles, rejecting missing or inconsistent inputs.
- [x] A documented minimal closure/property provider specifies its assumptions and required independent variables, computes declared derived quantities, and checks analytic reference cases.
- [x] A public example returns a thermochemical state from an exported bundle in a fresh process, preserving schema, closure configuration, and required property assets.
- [x] Configurable positivity/species-normalisation transforms and conservation/constraint metrics clearly distinguish enforced from measured properties; invalid configurations fail explicitly.
- [x] Evaluate any nonlinear post-POD transforms on reconstructed outputs, reporting per-species errors and constraint violations without claiming preserved linear POD properties.
- [x] Chemistry dependencies remain optional; the synthetic example makes no real-CFD accuracy claim and documents the dataset/schema/closure/error targets required for later scientific validation.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
