# 02: Compose and train custom architectures

**What to build:** Compose standard layers and user-defined layers into trainable models through one public protocol, with inspectable initialisation and direct advanced JAX access.

**Blocked by:** 01: Train and predict with a minimal MLP.

**Status:** ready-for-agent

- [ ] Sequential composition, the MLP convenience constructor, standard activations including tanh, and documented initialisers work through the public interface.
- [ ] A documented custom layer implements the same initialisation/application contract used by built-ins and trains through the standard trainer.
- [ ] Users can supply custom initialisation and observe the intended parameter values through public inspection.
- [ ] Equivalent composed and convenience models agree when given the same parameters; custom-layer gradients agree with an analytic or numerical reference.
- [ ] Examples explain architecture versus parameter ownership, state updates, random-key ownership, and how advanced users obtain JAX arrays and transformations.
