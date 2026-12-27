# DROPLETS v3

## Overview

v3 retains v2's four-class mel-spectrogram CNN but augments each training recording and adds deeper normalization/dropout.

## High-level intended flow

```text
WAV
 -> 22.05 kHz load
 -> pad/truncate to 22,050 samples
 -> original / time stretch / pitch shift
 -> mel-spectrogram
 -> 128 x 128 array
 -> augmented CNN training
```

## Repository layout

- `model.py`: augmentation and training.
- `record.py`/`classify.py`: capture/inference experiments.
- `spectrogram.py`: feature support.
- `defunctSpectrogram.py`: legacy/non-active spectrogram script.
- `Audio/`, `spectrogram/`, `Classify/`: data/runtime artifacts.

## Data preparation

For each `Audio/ClassA`–`ClassD` file:

1. `librosa.load(file_path, sr=22050)`;
2. pad/truncate to `target_length = 22050`;
3. time stretch at `rate=1.1`;
4. pitch shift by `n_steps=4`;
5. retain original padded/truncated audio;
6. create mel-spectrogram and resize to 128 × 128.

`pad_or_truncate()` uses zero padding or prefix truncation. Every variant is appended to `X` and is assigned the source class label.

## Model

The architecture is:

```text
Conv32 -> BatchNorm -> MaxPool
Conv64 -> BatchNorm -> MaxPool
Conv128 -> BatchNorm -> MaxPool
Flatten -> Dropout(0.5) -> Dense128 -> Dense4 softmax
```

Adam/categorical cross-entropy/accuracy is used, with 20 epochs, batch size 32, and 20% validation split. The HDF5 model is saved as `audio_classification_model.h5`.

## Feature representation

`create_spectrogram(y,sr)` creates a mel-spectrogram, converts to dB, and resizes to 128 × 128. `np.resize` can repeat data if the source shape does not match exactly.

## Changes from v2

v2 augments no source waveforms and uses Conv32/64/64 plus Dense64. v3 adds three variants, fixed 22,050-sample length, BatchNormalization, Conv128, Dropout, and more training epochs.

## Implementation notes

`defunctSpectrogram.py` is not the active training path as indicated by its name. Relative paths and augmentation/reshape behavior depend on the process working directory and audio dimensions.
