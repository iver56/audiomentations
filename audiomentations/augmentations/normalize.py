from typing import Literal

import numpy as np
from numpy.typing import NDArray

from audiomentations.core.transforms_interface import BaseWaveformTransform
from audiomentations.core.utils import (
    convert_decibels_to_amplitude_ratio,
    get_max_abs_amplitude,
)


class Normalize(BaseWaveformTransform):
    """
    Scale all channels by the same gain to reach the target sample peak in dBFS.
    The default target is 0 dBFS (a peak amplitude of 1).
    """

    supports_multichannel = True
    # Default for transforms pickled before the target was configurable.
    target_peak_dbfs = 0.0

    def __init__(
        self,
        apply_to: Literal["all", "only_too_loud_sounds"] = "all",
        p: float = 0.5,
        *,
        target_peak_dbfs: float = 0.0,
    ):
        super().__init__(p)
        assert apply_to in ("all", "only_too_loud_sounds")
        if not np.isfinite(target_peak_dbfs) or target_peak_dbfs > 0:
            raise ValueError("target_peak_dbfs must be finite and at most 0")
        self.apply_to = apply_to
        self.target_peak_dbfs = target_peak_dbfs

    def randomize_parameters(self, samples: NDArray[np.float32], sample_rate: int):
        super().randomize_parameters(samples, sample_rate)
        if self.parameters["should_apply"]:
            self.parameters["max_amplitude"] = float(get_max_abs_amplitude(samples))

    def apply(
        self, samples: NDArray[np.float32], sample_rate: int
    ) -> NDArray[np.float32]:
        peak = self.parameters["max_amplitude"]
        target = convert_decibels_to_amplitude_ratio(self.target_peak_dbfs)
        if self.apply_to == "only_too_loud_sounds" and peak <= target:
            return samples

        if peak > 0:
            normalized = samples / peak
            if target != 1.0:
                normalized *= target
            return normalized
        return samples
