---
name: Bug report
about: Report a reproducible problem with an existing transform
title: "[Bug]: "
labels: bug
---

## Description

<!-- What went wrong, in 1-2 sentences. -->

## Minimal reproducible example

```python
import numpy as np
from audiomentations import Compose, AddGaussianNoise

samples = np.zeros((32000,), dtype=np.float32)
augment = Compose([AddGaussianNoise(p=1.0)])
augmented = augment(samples=samples, sample_rate=16000)
```

<!-- Replace with the smallest code that still triggers the problem. -->

## Input audio

- Shape: <!-- e.g. (32000,) mono or (2, 32000) multichannel -->
- dtype: <!-- e.g. float32 -->
- Sample rate: <!-- e.g. 16000 -->

## Expected vs actual

Expected:

Actual (error message / traceback, if any):

## Environment

- audiomentations version:
- Python version:
- numpy version:
- librosa version:
- OS:
