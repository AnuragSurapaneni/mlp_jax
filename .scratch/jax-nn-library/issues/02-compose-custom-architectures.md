# 02: Compose and train custom architectures

**What to build:** Compose standard layers and user-defined layers into trainable models through one public protocol, with inspectable initialisation and direct advanced JAX access.

**Blocked by:** 01: Train and predict with a minimal MLP.

**Status:** resolved

- [x] Sequential composition, the MLP convenience constructor, standard activations including tanh, and documented initialisers work through the public interface.
- [x] A documented custom layer implements the same initialisation/application contract used by built-ins and trains through the standard trainer.
- [x] Users can supply custom initialisation and observe the intended parameter values through public inspection.
- [x] Equivalent composed and convenience models agree when given the same parameters; custom-layer gradients agree with an analytic or numerical reference.
- [x] Examples explain architecture versus parameter ownership, state updates, random-key ownership, and how advanced users obtain JAX arrays and transformations.

## Verification

Implemented and verified through the public behavioural interfaces. The completed suite passes 23 tests, including isolated float32/float64 checks, stochastic/stateful continuation, registered custom components, and fresh-process inference loading. Runnable examples, type checking, linting, formatting, wheel/source builds, and an independent clean-wheel smoke test pass. Standards and specification reviews found no remaining blockers after corrections.

Compatibility is limited to the documented pinned CPU stack. Current-release backends, GPU execution, and real-CFD scientific validation remain outside this completion claim.
