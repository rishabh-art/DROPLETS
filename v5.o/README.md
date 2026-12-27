# DROPLETS v5.o

## Purpose

v5.o is the initial v5 three-model experiment. It intends to replace v3/v4's single mel-spectrogram CNN with separate amplitude and frequency classifiers feeding a combined classifier.

## Repository files

- `data.py`: WAV-to-amplitude/frequency plot generation.
- `ampModel.py`: amplitude image model.
- `freqModel.py`: frequency image model.
- `classifierModel.py`: combining-model experiment.
- `classify.py`: live capture plus model-loading scaffold.

## Intended data flow

`data.py.process_audio_data()` iterates `ClassA`–`ClassD` under `Audio/`, creates matching directories under `Amplitude/` and `Frequency/`, and calls `generate_spectrogram()` for every entry.

Frequency mode calculates `S=np.abs(librosa.stft(y))`, converts to dB, and uses `plt.imshow`. Amplitude mode plots `y`. Figures have axes removed and are saved using the source basename plus `_freq.png` or `_amp.png`.

`ampModel.py` and `freqModel.py` train image classifiers from `Amplitude/` and `Frequency/` using `ImageDataGenerator(rescale=1/255)`. `classifierModel.py` contains the intended combining stage.

## Capture/classify

`classify.py.record_audio()` intends to capture five seconds of stereo 44.1 kHz audio to `Classify/recorded.wav`. `classify_audio()` loads frequency, amplitude, and combined HDF5 models.

The actual image preprocessing and combined prediction block is not implemented; comments replace the main model call flow.

## Technical details

- Amplitude feature: waveform plot.
- Frequency feature: STFT magnitude/dB plot.
- Separate output directories: `Amplitude/<class>/`, `Frequency/<class>/`.
- Capture: 44.1 kHz, 2 channels, 5 seconds.
- Combining model: `combined_model.h5` is referenced but absent from this subdirectory snapshot.

## Changes

v5.o is v5's first explicit separation of features and models. It is an architecture scaffold: data/model scripts are present, but runtime inference is incomplete.
