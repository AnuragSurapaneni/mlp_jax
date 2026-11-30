import numpy as np
import pytest
from mlp_jax import Adam, Linear, Trainer, named_parameters, replace_parameters


def test_freezing_groups_and_replacement_are_observable():
    model = Linear(1, 1, kernel_init="ones")
    trainer = Trainer(model, optimizer=Adam(0.1, weight_decay=0.2), frozen=["bias"])
    trainer.initialize(np.ones((2, 1)))
    params = named_parameters(trainer.state.params)
    np.testing.assert_array_equal(params["kernel"], [[1.0]])
    replaced = replace_parameters(
        trainer.state.params, {"kernel": np.array([[3.0]], dtype=np.float32)}
    )
    np.testing.assert_array_equal(replaced["kernel"], [[3.0]])
    with pytest.raises(ValueError, match="shape"):
        replace_parameters(trainer.state.params, {"kernel": np.ones((2,), np.float32)})
    trainer.fit(np.ones((2, 1)), np.zeros((2, 1)), epochs=2)
    np.testing.assert_array_equal(trainer.state.params["bias"], params["bias"])
    assert not np.array_equal(trainer.state.params["kernel"], params["kernel"])
    grouped = Trainer(
        Linear(1, 1), optimizer=Adam(0.1), groups={"kernel": Adam(0.01), "bias": Adam(0.2)}
    )
    grouped.fit(np.ones((2, 1)), np.zeros((2, 1)), epochs=1)
    with pytest.raises(ValueError, match="Unknown"):
        Trainer(Linear(1, 1), frozen=["missing"]).initialize(np.ones((1, 1)))


def test_parameter_rule_changes_require_explicit_reset():
    trainer = Trainer(Linear(1, 1))
    trainer.initialize(np.ones((1, 1)))
    trainer.frozen = ("kernel",)
    with pytest.raises(ValueError, match="reconfigure"):
        trainer.fit(np.ones((1, 1)), np.zeros((1, 1)), epochs=1)
    trainer.reconfigure_optimizer(frozen=["kernel"])
    initial = np.asarray(trainer.state.params["kernel"])
    trainer.fit(np.ones((1, 1)), np.zeros((1, 1)), epochs=1)
    np.testing.assert_array_equal(trainer.state.params["kernel"], initial)


def test_group_updates_match_known_adam_first_step_and_reject_ambiguity():
    trainer = Trainer(
        Linear(1, 1, kernel_init="ones", bias_init="ones"),
        groups={"kernel": Adam(0.01), "bias": Adam(0.2)},
        default_group=False,
    )
    trainer.fit(np.ones((1, 1)), np.zeros((1, 1)), epochs=1)
    np.testing.assert_allclose(trainer.state.params["kernel"], [[0.99]], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(trainer.state.params["bias"], [0.8], atol=3e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="Overlapping"):
        Trainer(Linear(1, 1), groups={"*": Adam(), "kernel": Adam()}).initialize([[1.0]])
    with pytest.raises(ValueError, match="Unmatched"):
        Trainer(Linear(1, 1), groups={"kernel": Adam()}, default_group=False).initialize([[1.0]])
    with pytest.raises(ValueError, match="dtype"):
        replace_parameters(trainer.state.params, {"bias": np.ones((1,), np.int32)})


def test_callback_optimizer_reset_takes_effect_next_epoch():
    trainer = Trainer(Linear(1, 1, kernel_init="ones"), optimizer=Adam(0.1), frozen=["bias"])

    def change(trainer, metrics):
        if trainer.epoch == 1:
            trainer.reconfigure_optimizer(optimizer=Adam(0.3), frozen=["bias"])

    trainer.fit([[1.0]], [[-10.0]], epochs=2, callbacks=[change])
    np.testing.assert_allclose(trainer.state.params["kernel"], [[0.6]], atol=5e-6, rtol=1e-6)
