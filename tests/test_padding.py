import random

import numpy as np
import pytest
from numpy import array_equal

from audiomentations import Padding


@pytest.mark.parametrize("mode", ["silence", "wrap", "reflect"])
@pytest.mark.parametrize("pad_section", ["start", "end"])
def test_padding_mono_1d(mode, pad_section):
    random.seed(546)
    samples = np.array([0.5, 0.6, -0.2, 1.0], dtype=np.float32)
    sample_rate = 16000
    input_shape = samples.shape
    augmenter = Padding(mode=mode, pad_section=pad_section, p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert samples.dtype == np.float32
    assert samples.shape == input_shape


def test_padding_mono_2d():
    samples = np.array(
        [[0.9, 0.5, -0.25, -0.125, 0.0]],
        dtype=np.float32,
    )
    sample_rate = 16000
    input_shape = samples.shape

    augmenter = Padding(p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert samples.dtype == np.float32
    assert samples.shape == input_shape


@pytest.mark.parametrize("mode", ["silence", "wrap", "reflect"])
@pytest.mark.parametrize("pad_section", ["start", "end"])
def test_padding_multichannel(mode, pad_section):
    samples = np.array(
        [
            [0.9, 0.5, -0.25, -0.125, 0.0],
            [0.95, 0.5, -0.25, -0.125, 0.0],
            [0.95, 0.5, -0.25, -0.125, 0.0],
        ],
        dtype=np.float32,
    )
    sample_rate = 16000
    input_shape = samples.shape

    augmenter = Padding(mode=mode, pad_section=pad_section, p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert samples.dtype == np.float32
    assert samples.shape == input_shape


def test_padding_reflect_start():
    samples = np.array([0.5, 0.6, 0.9, -0.2, 1.0], dtype=np.float32)
    sample_rate = 16000
    augmenter = Padding(
        mode="reflect",
        pad_section="start",
        min_fraction=0.4,
        max_fraction=0.4,
        p=1.0,
    )
    samples = augmenter(samples=samples, sample_rate=sample_rate)
    assert array_equal(samples, np.array([1.0, -0.2, 0.9, -0.2, 1.0], dtype=np.float32))


def test_padding_reflect_end():
    samples = np.array([0.5, 0.6, 0.9, -0.2, 1.0], dtype=np.float32)
    sample_rate = 16000
    augmenter = Padding(
        mode="reflect",
        pad_section="end",
        min_fraction=0.4,
        max_fraction=0.4,
        p=1.0,
    )
    samples = augmenter(samples=samples, sample_rate=sample_rate)
    assert array_equal(samples, np.array([0.5, 0.6, 0.9, 0.6, 0.5], dtype=np.float32))


def test_pad_nothing():
    samples = np.array([0.5, 0.6, -0.2, 0.1], dtype=np.float32)
    sample_rate = 16000
    input_shape = samples.shape
    augmenter = Padding(min_fraction=0.0, max_fraction=0.0, p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert array_equal(samples, np.array([0.5, 0.6, -0.2, 0.1], dtype=np.float32))
    assert samples.dtype == np.float32
    assert samples.shape == input_shape


def test_pad_everything():
    samples = np.array([0.5, 0.6, -0.2, 0.7], dtype=np.float32)
    sample_rate = 16000
    input_shape = samples.shape
    augmenter = Padding(min_fraction=1.0, max_fraction=1.0, p=1.0)
    samples = augmenter(samples=samples, sample_rate=sample_rate)

    assert not np.any(samples)
    assert samples.dtype == np.float32
    assert samples.shape == input_shape


@pytest.mark.parametrize("mode", ["wrap", "reflect"])
@pytest.mark.parametrize("pad_section", ["start", "end"])
def test_padding_full_fraction_keeps_one_source_sample_per_channel(mode, pad_section):
    samples = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float32)
    augmenter = Padding(
        mode=mode, pad_section=pad_section, min_fraction=1.0, max_fraction=1.0, p=1.0
    )
    output = augmenter(samples=samples, sample_rate=16000)

    edge = samples[:, -1:] if pad_section == "start" else samples[:, :1]
    assert array_equal(output, np.repeat(edge, samples.shape[-1], axis=-1))
    assert output.dtype == samples.dtype


@pytest.mark.parametrize("mode", ["wrap", "reflect"])
def test_padding_rounded_to_one_sample(mode):
    samples = np.array([0.5], dtype=np.float32)
    augmenter = Padding(mode=mode, min_fraction=0.7, max_fraction=0.7, p=1.0)

    assert array_equal(augmenter(samples=samples, sample_rate=16000), samples)


def test_frozen_padding_on_shorter_clip():
    augmenter = Padding(mode="wrap", min_fraction=0.5, max_fraction=0.5, p=1.0)
    samples = np.arange(1, 9, dtype=np.float32)
    long_output = augmenter(samples=samples, sample_rate=16000)
    augmenter.freeze_parameters()

    short_output = augmenter(samples=samples[:3], sample_rate=16000)
    assert array_equal(short_output, np.ones(3, dtype=np.float32))
    assert array_equal(augmenter(samples=samples, sample_rate=16000), long_output)
