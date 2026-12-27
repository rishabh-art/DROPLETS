# DROPLETS v1

## Overview

v1 is the earliest source line in the repository. It is intended to build an audio classifier for bathroom sounds by recording labeled examples, converting each recording to a mel-spectrogram, and training a convolutional neural network.

The project objective is broader than v1's checked implementation: the later versions move toward detecting bathroom water use, classifying it, applying volume estimates, and reporting to a mobile/cloud destination. v1 itself has no volume formula, Raspberry Pi product loop, or mobile-app integration.

## Repository layout

- `record.py`: Tkinter/PyAudio recording utility.
- `model.py`: spectrogram preprocessing and CNN training.
- `Audio/`: class-specific datasets.
- `Trial/`: separate experimental scripts and trial WAV files.

## High-level intended flow

```text
Tkinter/PyAudio recorder
  -> WAV in Audio/<class>
  -> librosa mel-spectrogram
  -> dB conversion
  -> 128 x 128 array
  -> Keras CNN
  -> class probability
```

The root v1 scripts do not form a persistent end-to-end application: `model.py` does not save its model.

## Recording: `record.py`

`AudioRecorder.__init__()` configures:

- `chunk = 1024`
- `format = pyaudio.paInt16`
- `channels = 1`
- `rate = 44100`
- `record_seconds = 5`

The Tkinter window has a dropdown for Tap, Flush, Shower, and Background. `record()` opens a stream, reads the configured number of chunks, closes it, maps the selection to `ClassA`–`ClassD`, creates `audio/<class>/`, and writes a timestamped WAV.

The selected mappings are:

- Flush → `ClassA`
- Tap → `ClassB`
- Shower → `ClassC`
- Background → `ClassD`

The recorder creates lowercase `audio/`, while `model.py` reads uppercase `Audio/`.

## Training: `model.py`

`create_spectrogram()`:

1. calls `librosa.load(file_path, sr=22050)`;
2. creates `librosa.feature.melspectrogram`;
3. converts to dB using `librosa.power_to_db(spect, ref=np.max)`; and
4. resizes to 128 × 128 using `np.resize`.

The root script uses `classes = ["ClassA", "ClassB", "ClassC"]`. It enumerates those directories under `baseDir = "Audio"`, adds all directory entries, reshapes `X` to `(N,128,128,1)`, and creates three-way one-hot labels.

The CNN is:

```text
Conv2D(32,3x3,reLU)
  -> MaxPool(2x2)
  -> Conv2D(64,3x3,reLU)
  -> MaxPool(2x2)
  -> Conv2D(64,3x3,reLU)
  -> Flatten
  -> Dense(64,reLU)
  -> Dense(3,softmax)
```

It is compiled with Adam/categorical cross-entropy/accuracy and trained for 10 epochs with 20% validation split.

## Data and file assumptions

- `model.py` has no file-extension filter and attempts to process each directory entry.
- The dataset is expected beside the script under `Audio/`.
- Recorder output uses `audio/`, causing a working-directory/case mismatch on case-sensitive systems.
- The model script includes no save call or runtime `predict()` entry point.

## `Trial/`

`Trial/` has independent `record.py`, `model.py`, `classify.py`, and trial WAV files. It is intended as a smaller experimental copy of the v1 classifier flow. It should be read as a separate trial rather than a maintained subproduct.

## Changes relative to later versions

v1 establishes the ClassA–D naming, desktop collection, mel-spectrogram features, and CNN direction. v2 adds a saved model and runtime feedback GUI; v3/v4 add augmentation and deeper regularized networks; v5 changes to amplitude/frequency representations; later versions add live monitoring and volume estimates.
