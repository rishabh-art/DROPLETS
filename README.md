# DROPLETS v4

## Overview

v4 is a snapshot/continuation of v3's augmented mel-spectrogram CNN. The principal `model.py` implementation is substantially the same in the checked repository.

## Intended flow

```text
Audio/ClassA-D
 -> load at 22.05 kHz
 -> pad/truncate to 22,050
 -> original, time stretch, pitch shift
 -> mel-spectrogram / dB / 128 x 128
 -> Keras CNN
 -> audio_classification_model.h5
```

## Repository layout

- `model.py`: principal training script.
- `record.py`/`classify.py`: capture/inference support.
- `spectrogram.py`, `defunctSpectrogram.py`: feature/legacy support.
- `Audio/`, `spectrogram/`, `Classify/`: data and runtime assets.
- `audio_classification_model.h5`: saved classifier.

## Training implementation

`pad_or_truncate()` zero-pads or truncates to 22,050. `augment_audio()` returns original, time-stretched (`rate=1.1`), and pitch-shifted (`n_steps=4`) waveforms. `create_spectrogram()` makes a mel-spectrogram, dB-converts it, and resizes to 128 × 128.

Labels are enumerated from `ClassA`–`ClassD` and one-hot encoded.

The network is Conv32-BN-pool → Conv64-BN-pool → Conv128-BN-pool → flatten → Dropout0.5 → Dense128 → Dense4 softmax. Training uses Adam/categorical cross-entropy/accuracy, 20 epochs, batch 32, and 20% validation.

## Changes from v3

No clearly significant implementation difference exists between v3 and v4's principal `model.py`: target length, augmentation, feature shape, architecture, compile settings, epochs, and batch size are effectively aligned.

Supporting scripts/naming/assets are therefore the main snapshot differences in the checked repository. v4 should not be described as a proven architectural upgrade over v3 based only on this source.

## Scope

v4 contains no checked volume formula or live Pi/mobile product loop. It remains primarily an audio-classification experiment and uses working-directory-relative paths.
