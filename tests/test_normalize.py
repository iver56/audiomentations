import numpy as np
import pytest
from numpy.testing import assert_array_equal

from audiomentations import Normalize


def test_normalize_positive_peak():
    samples = np.array([0.5, 0.6, -0.2, 0.0], dtype=np.float32)
    sample_rate = 16000
    augmenter = Normalize(p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert np.amax(samples) == 1.0
    assert samples.dtype == np.float32
    assert samples.shape[-1] == 4


def test_normalize_negative_peak():
    samples = np.array([0.5, 0.6, -0.8, 0.0], dtype=np.float32)
    sample_rate = 16000
    augmenter = Normalize(p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert np.amin(samples) == -1.0
    assert samples[-1] == 0.0
    assert samples.dtype == np.float32
    assert samples.shape[-1] == 4


def test_normalize_all_zeros():
    samples = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sample_rate = 16000
    augmenter = Normalize(p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert np.amin(samples) == 0.0
    assert samples[-1] == 0.0
    assert samples.dtype == np.float32
    assert samples.shape[-1] == 4


def test_normalize_multichannel():
    samples = np.array(
        [[0.9, 0.5, -0.25, -0.125, 0.0], [0.95, 0.5, -0.25, -0.125, 0.0]],
        dtype=np.float32,
    )
    sample_rate = 16000
    augmenter = Normalize(p=1.0)
    processed_samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert_array_equal(processed_samples, samples / 0.95)
    assert processed_samples.dtype == np.float32


def test_normalize_multichannel_conditionally():
    sample_rate = 16000
    augmenter = Normalize(apply_to="only_too_loud_sounds", p=1.0)

    samples = np.array(
        [[0.9, 0.5, -0.25, -0.125, 0.0], [0.95, 0.5, -0.25, -0.125, 0.0]],
        dtype=np.float32,
    )
    processed_samples = augmenter(samples=samples, sample_rate=sample_rate)
    assert_array_equal(processed_samples, samples)
    assert processed_samples.dtype == np.float32

    samples_too_loud = np.array(
        [[0.9, 0.5, -0.25, -0.125, 0.0], [1.2, 0.5, -0.25, -0.125, 0.0]],
        dtype=np.float32,
    )
    processed_samples = augmenter(samples=samples_too_loud, sample_rate=sample_rate)
    assert_array_equal(processed_samples, samples_too_loud / 1.2)
    assert processed_samples.dtype == np.float32


@pytest.mark.parametrize("apply_to", ["all", "only_too_loud_sounds"])
def test_normalize_to_target_peak_multichannel(apply_to):
    samples = np.array([[0.25, -0.75], [0.375, 0.0]], dtype=np.float32)
    augmenter = Normalize(apply_to=apply_to, target_peak_dbfs=-6.0, p=1.0)
    result = augmenter(samples, sample_rate=16000)

    target = 10 ** (-6.0 / 20)
    np.testing.assert_allclose(result, samples / 0.75 * target)
    assert result.dtype == np.float32
    assert augmenter.get_transform_init_args()["target_peak_dbfs"] == -6.0


@pytest.mark.parametrize("peak", [0.0, 0.25])
def test_quiet_input_below_target(peak):
    samples = np.array([-peak, peak], dtype=np.float32)
    out = Normalize("only_too_loud_sounds", 1.0, target_peak_dbfs=-6.0)(
        samples, sample_rate=16000
    )
    assert_array_equal(out, samples)


def test_target_peak_can_amplify_a_quiet_input():
    samples = np.array([-0.25, 0.125], dtype=np.float32)
    out = Normalize(target_peak_dbfs=-6.0, p=1.0)(samples, sample_rate=16000)
    np.testing.assert_allclose(out, np.array([-1.0, 0.5]) * 10 ** (-6.0 / 20))


@pytest.mark.parametrize("invalid", [1.0, np.inf, -np.inf, np.nan])
def test_invalid_target_peak_dbfs(invalid):
    with pytest.raises(ValueError, match="target_peak_dbfs"):
        Normalize(target_peak_dbfs=invalid)
