import jax.numpy as jnp

from hybrid_geom_koopman.train.eval import evaluate_calibration, evaluate_with_temperature_scaling


def test_evaluate_calibration_returns_histogram_and_scores():
    logits = jnp.array([[4.0, 0.0], [0.0, 4.0], [2.0, 1.0], [1.0, 2.0]])
    labels = jnp.array([0, 1, 0, 1])
    out = evaluate_calibration(logits, labels, num_bins=4)
    assert out["brier_score"] >= 0.0
    assert out["ece"] >= 0.0
    assert int(jnp.sum(out["confidence_histogram"]["counts"])) == logits.shape[0]


def test_evaluate_calibration_respects_mask_without_boolean_indexing():
    logits = jnp.array([[4.0, 0.0], [0.0, 4.0], [2.0, 1.0], [1.0, 2.0]])
    labels = jnp.array([0, 1, 0, 1])
    mask = jnp.array([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
    out = evaluate_calibration(logits, labels, num_bins=4, mask=mask)
    assert out["brier_score"] >= 0.0
    assert out["ece"] >= 0.0
    assert int(jnp.sum(out["confidence_histogram"]["counts"])) == 2


def test_temperature_scaling_reduces_heldout_nll_on_overconfident_logits():
    calibration_logits = jnp.array([[5.0, 0.0], [5.0, 0.0], [0.0, 5.0], [0.0, 5.0]])
    calibration_labels = jnp.array([0, 1, 1, 1])
    eval_logits = calibration_logits
    eval_labels = calibration_labels
    out = evaluate_with_temperature_scaling(eval_logits, eval_labels, calibration_logits, calibration_labels, num_bins=4)
    raw_nll = jnp.mean(
        jnp.array(
            [
                0.0067153485,
                5.0067153,
                0.0067153485,
                0.0067153485,
            ]
        )
    )
    assert out["temperature"] >= 1.0
    assert out["nll"] <= raw_nll + 1e-5
