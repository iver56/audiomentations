import numpy as np
import pytest

from audiomentations import ClippingDistortion


def test_distort():
    sample_len = 1024
    samples_in = np.random.normal(0, 1, size=sample_len).astype(np.float32)
    sample_rate = 16000
    augmenter = ClippingDistortion(
        min_percentile_threshold=20, max_percentile_threshold=40, p=1.0
    )

    samples_out = augmenter(samples=samples_in, sample_rate=sample_rate)
    assert samples_out.dtype == np.float32
    assert len(samples_out) == sample_len
    assert sum(abs(samples_out)) < sum(abs(samples_in))


def test_distort_multichannel():
    sample_len = 32000
    samples_in = np.random.normal(0, 1, size=(2, sample_len)).astype(np.float32)
    sample_rate = 16000
    augmenter = ClippingDistortion(
        min_percentile_threshold=20, max_percentile_threshold=40, p=1.0
    )

    samples_out = augmenter(samples=samples_in, sample_rate=sample_rate)
    assert samples_out.dtype == np.float32
    assert samples_out.shape == samples_in.shape
    assert np.sum(np.abs(samples_out)) < np.sum(np.abs(samples_in))
    assert np.amax(samples_out[0, :]) == pytest.approx(np.amax(samples_out[1, :]))


@pytest.mark.parametrize("percentile", [0, 1, 2, 3, 5, 40, 99, 100])
@pytest.mark.parametrize("shape", [(1000,), (2, 500)])
def test_fixed_percentile_threshold(percentile, shape):
    samples = np.linspace(-1, 1, num=1000, dtype=np.float32).reshape(shape)
    original = samples.copy()
    augmenter = ClippingDistortion(
        min_percentile_threshold=percentile,
        max_percentile_threshold=percentile,
        p=1.0,
    )

    result = augmenter(samples=samples, sample_rate=16000)

    # With 1000 distinct equispaced samples, the two tails together
    # contain exactly 10 samples per configured percentile point.
    assert np.count_nonzero(result != original) == 10 * percentile
    assert np.count_nonzero(result > original) == 5 * percentile
    assert np.count_nonzero(result < original) == 5 * percentile
    assert result.shape == samples.shape
    assert result.dtype == samples.dtype
    np.testing.assert_array_equal(samples, original)
