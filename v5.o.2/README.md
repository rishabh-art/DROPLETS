# DROPLETS v5.o.2

## Purpose

v5.o.2 adds live capture and immediate three-model classification.

## Intended flow

`record_audio(file_path,duration=5,fs=44100)` uses SoundDevice to capture stereo float data and writes `Classify/recorded.wav` with SoundFile.

`create_temp_graphs(file_path)`:

- loads with Librosa;
- creates an STFT/dB frequency image;
- creates an absolute-amplitude plot;
- returns `temp_freq.png` and `temp_amp.png`.

`preprocess_image()` opens the PNG, converts RGB, resizes to 150 × 150, normalizes, and adds a batch dimension.

`classify_sound()` loads all three HDF5 models, records, creates graphs, runs both feature models, combines their prediction vectors, and prints argmax.

## Label and feedback behavior

The runtime list is `['ClassA','ClassB','ClassD']`, so v5.o.2's checked label mapping differs from v5.o.1's four-label mapping and dataset `ClassC`.

After prediction, feedback can move `recorded.wav` to `Audio/<correct class>/`. No retraining call follows.

## Technical details

- Capture: 44.1 kHz, 2 channels, 5 seconds.
- Feature image shape: 150 × 150 × 3.
- Runtime models: separate frequency/amplitude HDF5 plus combining HDF5.
- Feedback: file relocation.

## Changes from v5.o.1

v5.o.2 changes from user-supplied file to live capture and immediate temporary graph creation. The runtime class set and earlier label mapping are inconsistent and require source-side alignment.
