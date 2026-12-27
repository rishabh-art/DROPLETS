# DROPLETS v8.o

## Summary

v8.o is a major classifier redesign using MFCC feature vectors and a Conv1D/LSTM/Attention model instead of v5 graph CNNs or v6/v7 raw `.pkl` vectors.

## Intended pipeline

```text
WAV
 -> 44.1 kHz load
 -> optional background mel-profile subtraction
 -> mel-to-time reconstruction
 -> 40 MFCCs
 -> mean across time
 -> 40-value NumPy feature
 -> Conv1D/LSTM/Attention network
 -> class
```

## Preprocessing

`preprocess_audio.py` loads `Data/Background/background_noise.wav` and computes a mean mel-spectrogram column as `noise_profile`.

For each `Data/<category>/<file>`:

1. load/resample to 44.1 kHz;
2. compute mel-spectrogram;
3. subtract the background profile;
4. clamp negative values;
5. reconstruct audio;
6. extract 40 MFCC coefficients;
7. average across time;
8. save `Processed/<category>/<name>.npy`.

## Training

`train_model.py.load_data()` discovers labels from `Processed/` directory names and loads `.npy` arrays. Labels are one-hot encoded.

The model is Input → Conv1D(64,3,reLU) → MaxPool1D → LSTM64(return sequences) → Attention on itself → Flatten → Dense128/reLU → Dropout0.5 → softmax.

Adam/categorical cross-entropy/accuracy is used for 25 epochs, batch 16, and 20% validation. `MODEL_SAVE_PATH` is `model/advanced_water_model.h5`.

## Live prediction

`predict_real_time.py` is intended to load the H5 model, extract the mean 40-MFCC feature from `live_audio.wav`, expand to a batch, predict, and map argmax 0–3 to Flush/Tap/Shower/Background.

## Supporting files

- `record_audio.py`: capture support.
- `data_augmentation.py`: augmentation experiment.
- `requirements.txt`: intended dependencies.

## Changes

v8 abandons v5 graph image classifiers and v6/v7 hierarchical raw-vector `.pkl` classification in favor of 40-dimensional MFCC summaries and a sequence network. No volume-estimation or ThingSpeak stage is present in v8.o.
