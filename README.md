# DROPLETS v2

## Overview

v2 extends v1 into a saved, four-class desktop classifier. The intent is to train a Keras CNN, save it to disk, record live audio, classify the recording, display confidence, and use a feedback GUI to update the model.

## Repository layout

- `model.py`: dataset feature extraction and training.
- `classify.py`: live record, inference, and feedback.
- `record.py`: desktop dataset recorder.
- `spectrogram.py`: spectrogram support.
- `Audio/`: training datasets.
- `spectrogram/` and `Classify/`: runtime/saved feature artifacts.
- `audio_classification_model.h5`: saved classifier.
- `feedback_log.txt`: feedback/log artifact.

## Intended runtime flow

```text
record.py / classify.py
  -> WAV
  -> librosa mel-spectrogram
  -> dB + 128 x 128 resize
  -> CNN
  -> class/confidence
  -> feedback GUI
  -> one-sample model update
```

## Training

`model.py` reads `base_dir = "Audio"` and `classes = ["ClassA","ClassB","ClassC","ClassD"]`. `create_spectrogram(file_path)` loads at 22.05 kHz, makes a mel-spectrogram, converts to dB, resizes to 128 × 128, and saves a timestamp-named `.npy` in `spectrogram/`.

The arrays are reshaped to `(N,128,128,1)` and labels are four-way one-hot. The CNN is Conv32 → pool → Conv64 → pool → Conv64 → flatten → Dense64 → Dense4 softmax. It is trained for 10 epochs with Adam/categorical cross-entropy/accuracy and 20% validation.

The model is saved to `audio_classification_model.h5`.

## Runtime classification

`classify.py` loads the HDF5 model and creates output directories. `record_audio()` records three seconds at 44.1 kHz through SoundDevice, writes `Classify/recorded_audio.wav` with Wavio, and `create_spectrogram()` converts it to the same 128 × 128 × 1 representation.

`classify_audio()` calls `model.predict`, takes argmax, prints/shows confidence and probability vector. The Tkinter feedback window defaults actual class to the prediction and offers an accuracy slider from -10 to 10.

## Feedback update

`adjust_weights()`:

1. maps actual class to index;
2. converts slider score to `feedback_score/10`;
3. creates weight `max(0.5,1+feedback_multiplier)`;
4. scales a one-hot target;
5. recompiles Adam 0.001/categorical cross-entropy;
6. performs one fit epoch; and
7. saves the model again.

This is an online-feedback experiment. `feedback_log.txt` is present but the shown feedback callback does not clearly read or append it.

## Data and path details

- Relative paths are based on the process working directory.
- Spectrogram `.npy` names use second-resolution timestamps and can collide.
- The GUI creates `spectrogram/` and `Classify/` in the working directory.
- `record.py` is for dataset collection rather than being the runtime model entry point.

## Changes from v1

v2 adds `ClassD` (a class for background audio), model saving, live desktop classification, and feedback updating. v1's root training is unsaved and has no root runtime GUI; v2's saved-model and feedback workflow is a significant increase in product-like structure.
