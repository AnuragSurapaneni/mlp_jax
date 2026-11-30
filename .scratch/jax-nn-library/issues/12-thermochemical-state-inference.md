# 12: Retrieve schema-defined thermochemical outputs

**What to build:** Train and export a clearly synthetic thermochemical example that returns named state quantities under an explicit schema and closure, with configurable constraints and violation metrics.

**Blocked by:** 10: Export the complete conditions-to-field pipeline.

**Status:** ready-for-agent

- [ ] The schema declares quantities, units, fixed species ordering, and supplied/predicted/derived roles, rejecting missing or inconsistent inputs.
- [ ] A documented minimal closure/property provider specifies its assumptions and required independent variables, computes declared derived quantities, and checks analytic reference cases.
- [ ] A public example returns a thermochemical state from an exported bundle in a fresh process, preserving schema, closure configuration, and required property assets.
- [ ] Configurable positivity/species-normalisation transforms and conservation/constraint metrics clearly distinguish enforced from measured properties; invalid configurations fail explicitly.
- [ ] Evaluate any nonlinear post-POD transforms on reconstructed outputs, reporting per-species errors and constraint violations without claiming preserved linear POD properties.
- [ ] Chemistry dependencies remain optional; the synthetic example makes no real-CFD accuracy claim and documents the dataset/schema/closure/error targets required for later scientific validation.
