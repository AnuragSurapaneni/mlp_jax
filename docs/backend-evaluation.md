# Backend evaluation

Research date: 2026-11-30. Recommendation: **Flax NNX + Optax + Orbax**, behind a small wrapper-owned functional interface. This recommendation combines official API documentation with the limited executable comparison below; it is not a claim that current releases have been tested locally.

## Comparison

| Candidate | Fit for this wrapper | Cost and limitation |
| --- | --- | --- |
| Flax NNX | Natural object-oriented custom layers; split/merge separates static graph, parameter variables and other state for explicit advanced calls. | Reference semantics and graph/state reconstruction need a deliberate boundary; pin versions and test adapters. |
| Flax Linen | Explicit init/apply variables, RNG dictionaries and mutable state collections map directly to a functional interface. | Module lifecycle and lifted transformations add concepts beneath a beginner-facing wrapper. |
| Equinox | Modules are PyTrees; partition/combine and filtered transforms make custom scientific models concise. | Trainable arrays versus state require deliberate selection; standard layers commonly use per-example semantics and explicit vmap batching. |
| Optax | Shared optimizer foundation for any candidate; partition supports parameter groups and zero-update frozen groups. | A masked optimizer alone does not mean parameters are frozen; use explicit zero updates or exclude frozen leaves. |
| Orbax | Shared checkpoint foundation for numerical PyTrees, including optimizer state. | Reconstruct architecture and tree schema separately; a numerical checkpoint is not a self-describing inference application. |

NNX is the preferred new-user Flax API, while Linen remains supported and is not slated for near-term deprecation. This makes NNX the stronger default for a new general NN wrapper; choosing Linen remains reasonable for direct compatibility with existing Linen models. [Flax project documentation](https://flax.readthedocs.io/en/stable/)

NNX explicitly supports splitting a module into GraphDef and State and splitting variable state by filters; merge reconstructs a module. Put this conversion at the wrapper boundary rather than exposing a mutable live model as the only advanced interface. [NNX functional API](https://flax.readthedocs.io/en/stable/nnx_basics.html)

Linen init produces variable collections and apply accepts variables, named RNG streams and specified mutable collections. It already offers the desired explicit separation, though the wrapper must retain the collection structure. [Linen lifecycle](https://flax-linen.readthedocs.io/en/latest/developer_notes/module_lifecycle.html)

Equinox partition/combine separates arrays from static objects and filter_jit/filter_grad perform leaf-level transform selection. Its explicit state API returns (model, state), with StateIndex identifying stateful values. It is the strongest alternative if functional scientific-model composition is more important than familiar object-oriented training. [Equinox overview](https://docs.kidger.site/equinox/all-of-equinox/), [stateful API](https://docs.kidger.site/equinox/api/nn/stateful/)

## Proposed boundary

The simple API owns model construction and Trainer orchestration. The advanced API should expose params, non-parameter state, optimizer state, RNG state and step explicitly, with static architecture/configuration separate. A custom apply function consumes params/state/inputs/key and returns predictions/new state; a custom train step consumes and returns the full training state. This is a wrapper design recommendation, not an existing standard signature.

For NNX implement that contract using split(model, nnx.Param, ...) and merge; propagate non-parameter and random-stream updates explicitly. Named NNX random streams have state, so saving initial seeds alone is insufficient for continuation. [NNX randomness](https://flax.readthedocs.io/en/stable/guides/randomness.html)

Use Optax directly at the functional boundary instead of tying Trainer to the convenience NNX Optimizer. The current documented NNX convenience API requires wrt and update(model, grads), which differs from older examples; matching gradient and optimizer filters is required. [NNX optimizer](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/training/optimizer.html)

Expose stable parameter paths and selectors for freezing and optimizer groups. Optax partition routes labeled leaves to different transforms; a frozen group can use set_to_zero. Changing groups mid-run needs an explicit optimizer-state migration or reinitialization policy. The latter is a wrapper requirement inferred from optimizer-state structure, not a verified automatic library feature. [Optax freezing example](https://optax.readthedocs.io/en/latest/_collections/examples/freezing_parameters.html)

For PINNs expose ordinary pure prediction functions for nested grad/jacfwd/jacrev, with smooth activations such as tanh. JAX supports higher derivatives by composing transforms. Avoid hiding state mutation or random draws inside a derivative target. Float64 requires enabling JAX x64 early and selecting both parameter and compute dtype; float32 remains explicit even when x64 is enabled. [JAX differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html), [dtype policy](https://docs.jax.dev/en/latest/101/default_dtypes.html)

CNNs can reuse the same state contract; NNX and Equinox document convolution/normalization layers. GNN message passing and PINN residuals should enter as custom modules and losses, not require an MLP-specific Trainer. This is an architectural inference, not an executed CNN/GNN/PINN integration. [NNX layer reference](https://flax.readthedocs.io/en/latest/api_reference/index.html), [Equinox layer reference](https://docs.kidger.site/equinox/api/nn/stateful/)

## Persistence requirements

A continuation checkpoint must include params, non-parameter state, optimizer state, RNG stream/key state, global step and any sampler/shuffle position needed for the selected batching policy. Store schema version, model configuration, dtype, optimizer/schedule configuration and library versions alongside numerical trees. Store custom model/loss identifiers with a registration mechanism; do not promise arbitrary Python callables can be reconstructed from JSON.

NNX documentation restores state using an abstract model/template, then merge; the graph definition is reconstructed from trusted architecture code. Orbax supports saving and restoring numerical PyTrees. Keep Orbax behind a wrapper-owned adapter because current Orbax documentation distinguishes V1 and legacy APIs. [NNX checkpointing](https://flax.readthedocs.io/en/stable/guides/checkpointing.html), [Orbax checkpointing](https://orbax.readthedocs.io/en/latest/guides/checkpoint/orbax_checkpoint_101.html)

An inference bundle should contain model specification, weights, required non-parameter state, dtype/normalization metadata, input/output conventions and versioned loader metadata, omitting optimizer state. Equinox similarly requires a correctly structured deserialization template, and its documented example stores JSON hyperparameters with numerical leaves; neither solution removes the need for architecture reconstruction. [Equinox serialization](https://docs.kidger.site/equinox/api/serialisation/), [configuration example](https://docs.kidger.site/equinox/examples/serialisation/)

## Executed verification

Artifact: [examples/backend_probe.py](../examples/backend_probe.py). It was executed on one CPU device in an isolated environment using Python 3.13.12, JAX/jaxlib 0.4.38, Flax 0.10.4, Equinox 0.13.8, Optax 0.2.5 and orbax-checkpoint 0.11.5. The local x86_64 macOS resolver selected this compatibility stack; **these results do not verify the current online documentation versions**.

All three adapters passed in float32 and float64 with common initial weights: custom tanh affine layer, JIT-compiled Adam training with reduced loss, separate train/freeze groups, exact frozen-bias preservation, finite second input derivative, and Orbax restore followed by an exactly equal next deterministic training step. Final loss was 0.14019614458084106 (float32) and 0.140196140990647 (float64), equal across candidates within rtol=1e-6 and atol=1e-7. The checkpoint included and exactly restored a PRNG key.

Scope limits: this is a small custom layer, not an MLP benchmark; all candidates use a wrapper-style explicit dictionary and shared Optax step. It tests neither built-in stateful layers nor NNX optimizer convenience methods, stochastic continuation, sampler continuation, third derivatives, inference bundle loading, CNNs, GNNs, GPU execution, performance or current-release APIs. The stored RNG key was not consumed by the deterministic model. Successful deterministic continuation must not be represented as full stochastic continuation coverage.

The first import-only command inside the read-only sandbox failed because tempfile could not create a writable temporary directory through an Optax/Chex import. Running the comparison with approved temporary writes succeeded; this was an execution-permission issue, not a candidate backend failure.

Reproduce the compatibility run:

```bash
rtk proxy uv venv /tmp/mlp-jax-backend-evaluation
rtk proxy uv pip install --python /tmp/mlp-jax-backend-evaluation/bin/python jax==0.4.38 flax==0.10.4 equinox==0.13.8 optax==0.2.5 orbax-checkpoint==0.11.5
rtk proxy /tmp/mlp-jax-backend-evaluation/bin/python examples/backend_probe.py
```

Before committing implementation to a supported version range, run the comparison and expanded stateful/stochastic continuation tests on a platform with current JAX wheels (for example supported Linux or Apple Silicon), pin the resulting compatible package set, and record the installed versions. Check current-version NNX Variable/State access and Orbax API choices explicitly; the probe currently uses the verified compatibility-stack APIs.
