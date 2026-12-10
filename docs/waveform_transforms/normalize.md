# `Normalize`

_Added in v0.6.0_

Scale the waveform to the requested sample peak in dBFS. The default is 0 dBFS
(an absolute amplitude of 1). The same gain is applied to every channel.

# Normalize API

[`apply_to`](#apply_to){ #apply_to }: `str` • choices: `"all"`, `"only_too_loud_sounds"`
:   :octicons-milestone-24: Default: `"all"`. Defines the criterion for applying the transform.

    * **`"all"`**: Apply peak normalization to all inputs
    * **`"only_too_loud_sounds"`**: Apply peak normalization only to inputs where the maximum absolute peak is above the configured target

[`target_peak_dbfs`](#target_peak_dbfs){ #target_peak_dbfs }: `float`
:   Default: `0.0`. Target sample peak in decibels relative to full scale.
    Use a finite value at or below zero. For example, `Normalize(target_peak_dbfs=-6.0, p=1.0)`
    brings the loudest sample to an absolute amplitude of about 0.501.

[`p`](#p){ #p }: `float` • range: [0.0, 1.0]
:   :octicons-milestone-24: Default: `0.5`. The probability of applying this transform.

## Source code :octicons-mark-github-16:

[audiomentations/augmentations/normalize.py :octicons-link-external-16:](https://github.com/iver56/audiomentations/blob/main/audiomentations/augmentations/normalize.py){target=_blank}
