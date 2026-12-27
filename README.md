# DROPLETS

DROPLETS is a local Python prototype for monitoring bathroom water activity from audio, estimating usage, and publishing the current event and cumulative usage to ThingSpeak.

The project listens continuously through a microphone, looks for sound above a configured RMS threshold, records a fixed-length clip, asks one of two serialized machine-learning models to classify the clip, converts the predicted class into an event type and estimated water volume, buffers activity, and sends an update to a ThingSpeak channel.

This repository is an experimental, prototype-stage implementation. It contains no model-training pipeline or configuration system in the checked-in source; the trained `.pkl` estimators are used as supplied, and several assumptions (working directory, audio format, time-based usage, and cloud credentials) are hard-coded.

## Table of contents

1. [Project purpose](#project-purpose)
2. [High-level architecture](#high-level-architecture)
3. [Runtime data flow](#runtime-data-flow)
4. [Audio detection and capture](#audio-detection-and-capture)
5. [Classification pipeline](#classification-pipeline)
6. [Water-use estimation](#water-use-estimation)
7. [Cloud reporting](#cloud-reporting)
8. [Repository layout](#repository-layout)
9. [File reference](#file-reference)
10. [Running the project](#running-the-project)
11. [Configuration points](#configuration-points)
12. [Data and format assumptions](#data-and-format-assumptions)
13. [Implementation considerations](#implementation-considerations)
14. [Security and privacy considerations](#security-and-privacy-considerations)
15. [Possible extension areas](#possible-extension-areas)

## Project purpose

The prototype maps three water-use events to audio classes:

| Audio/model class | Application event | Estimation rule |
|---|---|---|
| `ClassA` | `Flush` | One fixed event of 3 liters |
| `ClassB` | `Tap` | 0.1 liters per second |
| `ClassC` | `Shower` | 0.15 liters per second |

`Background` is an application-side state used when no usable water event is identified or when monitoring logic is deciding that usage has ended. The normal two-stage estimator in `Classify.py` returns `ClassA`, `ClassB`, or `ClassC`.

The end goal implied by the code is a near-real-time dashboard of:

- the current/last event type (`field1` on ThingSpeak), and
- cumulative water usage (`field2` on ThingSpeak).

## High-level architecture

```text
Microphone
    |
    | sounddevice float32 input
    v
RMS gate (1-second listen)
    |
    | RMS > 0.02
    v
WAV recorder (5 seconds, mono, 44.1 kHz)
    |
    | overwrite Classify/recorded.wav
    v
Classification module (Classify.py)
    |
    +-- librosa waveform load
    +-- amplitude model: amplitude_model.pkl
    |       |
    |       +-- ClassA -> stop: Flush
    |       +-- ClassB/ClassC -> run frequency model
    |
    +-- or FFT magnitude: frequency_model.pkl
            |
            +-- index 0 -> ClassB (Tap)
            +-- index 1 -> ClassC (Shower)
    v
Event mapping
    |
    +-- fixed/duration rate -> usage buffer
    +-- background/end handling -> cumulative total
    v
ThingSpeak HTTP POST
```

The project has two source modules:

- `driver.py` owns hardware monitoring, recording, usage accounting, and remote reporting.
- `Classify.py` owns feature extraction and model inference.

The serialized models and WAV file are runtime data rather than source code.

## Runtime data flow

The normal entry point is `driver.py`:

1. Constants and usage rates are initialized.
2. `monitor_audio()` creates `Classify/` if necessary.
3. `is_audio_detected()` records approximately one second of mono audio at 44.1 kHz and calculates RMS.
4. If RMS is below `THRESHOLD`, the loop waits one second and retries.
5. If sound is detected, `record_audio()` records approximately five seconds and writes `Classify/recorded.wav`.
6. `predict()` in `Classify.py`:
   - loads `amplitude_model.pkl`;
   - loads the new WAV;
   - derives absolute waveform amplitude;
   - pads/truncates it to 22,050 values;
   - predicts an amplitude class index;
   - maps that index to `ClassA`, `ClassB`, or `ClassC`;
   - if the amplitude result is `ClassB` or `ClassC`, loads `frequency_model.pkl` and repeats inference on 22,050 FFT-magnitude values;
   - returns the final string.
7. `monitor_audio()` maps the class to a water event.
8. For a non-background event, usage is added to `usage_buffer`.
9. The loop continues monitoring. The source currently finalizes buffered usage and posts to ThingSpeak only in a background/end-detection branch described below.

## Audio detection and capture

### Detection

`is_audio_detected()`:

- prints `Listening for audio...`;
- calls `sounddevice.rec(...)` for `SAMPLING_RATE * 1` frames;
- waits for capture completion;
- converts the float32 buffer to RMS with NumPy;
- prints the RMS; and
- returns whether RMS exceeds `0.02`.

The captured detection buffer is held only transiently and is not saved. A successful gate starts a separate five-second capture.

### Recording

`record_audio(file_path)`:

- calls `sounddevice.rec(...)` for five seconds;
- waits for capture completion;
- opens the destination with Python's `wave` module;
- configures mono (`nchannels=1`), 16-bit samples (`sampwidth=2`), and 44.1 kHz;
- converts float32 values to signed 16-bit with `(audio_data * 32767).astype(np.int16)`; and
- writes the frames.

The float32 data is clipped only implicitly; values outside `[-1, 1]` can overflow or wrap during conversion. The destination is overwritten on each capture.

### Existing WAV

`Classify/recorded.wav` is a 44.1 kHz, mono, 16-bit PCM RIFF/WAVE file. Its inspected header reports a 441,000-byte data section, corresponding to 5 seconds at 44.1 kHz:

```text
441,000 bytes / (2 bytes/sample * 44,100 samples/second) = 5 seconds
```

It is both the initial/last recorded artifact and the file used for subsequent classification.

## Classification pipeline

### Loading and relative paths

`Classify.py` expects these paths relative to the process working directory:

```text
amplitude_model.pkl
frequency_model.pkl
Classify/recorded.wav
```

It resolves model and WAV paths from the process working directory rather than relative to `Classify.py`. Running `python driver.py` from the repository root is the intended layout.

### Amplitude feature

`extract_amplitude(file_path)` calls:

```python
librosa.load(file_path, sr=None)
np.abs(y)
```

This loads the original audio waveform and returns absolute sample magnitudes.

`classify_amplitude()`:

1. deserializes `amplitude_model.pkl` with `joblib.load`;
2. extracts amplitude;
3. pads with trailing zeros or truncates to exactly 22,050 values;
4. reshapes it to `(1, 22050)`; and
5. calls the estimator's `predict`.

The model is intended to be a scikit-learn estimator; binary metadata visible in the pickles identifies decision-tree model structures. Training parameters, training data, scikit-learn version, and feature semantics are managed outside this source snapshot.

### Frequency feature

`extract_frequency(file_path)` calls `librosa.load(..., sr=None)`, applies NumPy's FFT, and returns the magnitudes of the complex FFT result:

```python
np.abs(np.fft.fft(y))
```

`classify_frequency()` follows the same pad/truncate and 2-D reshape pattern.

No FFT windowing, frequency-bin selection, normalization, or log scaling is performed. The 22,050-bin target is independent of the source clip's duration and is the direct/truncated length of the FFT vector.

### Two-stage label mapping

`get_class_label(index, model_type)` is an ordered label lookup:

- amplitude model: index 0 → `ClassA`, 1 → `ClassB`, 2 → `ClassC`;
- frequency model: index 0 → `ClassB`, 1 → `ClassC`.

`predict()`:

1. predicts with the amplitude model;
2. maps the index;
3. runs the frequency model only if the amplitude result is `ClassB` or `ClassC`;
4. otherwise returns `ClassA`.

There is no probability or confidence output, and neither model stage is calibrated or checked for unexpected index values in the source.

### Module behavior

At the bottom of `Classify.py`, running the file directly invokes `predict()` without printing or persisting the result. Imported as `Classify`, `predict()` is available to `driver.py`.

Python import resolution is potentially affected by having both `Classify.py` and `Classify/` at the repository root. In normal Python import behavior, a matching module file can be imported where a package/directory would also match, subject to import search and module/package resolution. The project is written assuming `from Classify import predict` resolves `Classify.py`.

## Water-use estimation

`WATER_USAGE_RATES` is:

```text
Flush  3 liters/event
Tap    0.1 liters/second
Shower 0.15 liters/second
```

For `Flush`, `calculate_water_usage()` returns 3 liters irrespective of duration.

For `Tap` and `Shower`, the source calculates:

```text
duration * liters-per-second
```

The call from `monitor_audio()` does not pass a duration, so the default 5 seconds is used:

- Tap: 5 * 0.1 = 0.5 liters
- Shower: 5 * 0.15 = 0.75 liters

Any one classification cycle for these events adds that estimate to `usage_buffer`. A flush adds 3 liters. `total_water_usage` is only increased when the source's background branch commits `usage_buffer`.

The "buffer" is a Python number that accumulates usage from repeated event detections; it is not a rolling rate estimate.

### State loop

`monitor_audio()` maintains two application variables:

- `water_usage_in_progress`: whether a non-background event has been detected; and
- `usage_buffer`: usage accumulated since the last commit.

On a non-background detection:

- sets `water_usage_in_progress = True`;
- calculates usage;
- adds usage to the buffer; and
- prints the buffer.

On a later `ClassA`/`ClassB`/`ClassC` prediction mapped to `Background`, the source:

- if usage is in progress, sleeps 9 seconds;
- runs a one-second audio detection again;
- if no audio is detected, commits the buffer to `total_water_usage`, outputs the total, updates ThingSpeak with a background field value, and clears the buffer;
- if audio is still detected, prints “Additional water usage detected” and leaves usage in progress.

This branch is mainly defensive or legacy because `predict()` normally returns `ClassA`, `ClassB`, or `ClassC`. It is intended to handle `Background` from unexpected classifier output or future model changes.

## Cloud reporting

`update_thingspeak()` maps application events to numeric field values:

| Event | ThingSpeak field1 |
|---|---|
| `Flush` | 1 |
| `Tap` | 2 |
| `Shower` | 3 |
| `Background` | 0 |

The POST body contains:

- `api_key`: the configured write API key;
- `field1`: mapped event value; and
- `field2`: cumulative water usage.

The request is sent to `https://api.thingspeak.com/update` using `requests.post(...)`.

A 200 HTTP status is treated as success. The response body is not parsed in this implementation.

The source reports on the background/end branch rather than immediately after each event. Retries, timeouts, response parsing, and offline buffering are outside this implementation.

## Repository layout

```text
<repository root>/
|-- README.md                    Project documentation
|-- Classify.py                  Feature extraction and model inference
|-- driver.py                    Monitoring, capture, accounting, cloud update
|-- amplitude_model.pkl           Serialized amplitude-stage estimator
|-- frequency_model.pkl           Serialized frequency-stage estimator
|-- jaiGanesh.txt                Personal invocation/encouragement text
|-- Classify/
|   `-- recorded.wav              Latest/last 5-second capture
`-- venv/
    |-- Include/
    `-- Lib/
        `-- site-packages/        Bundled Python environment contents
```

The repository snapshot also contains `venv/Lib/site-packages/`, a copied/bundled environment. Packages and their contents are implementation dependencies/environment artifacts rather than project-specific source.

## File reference

### `driver.py`

The application entry point and operational monitor.

Key constants and variables:

- `WATER_USAGE_RATES`: event-to-estimation mapping.
- `total_water_usage`: cumulative usage committed to the application total.
- `SAMPLING_RATE = 44100`: microphone and WAV sample rate.
- `DURATION = 5`: recording length in seconds.
- `THRESHOLD = 0.02`: RMS gate.
- `AUDIO_FILE_PATH = "Classify/recorded.wav"`: overwrite target and classifier input.
- ThingSpeak URL, channel identifier, and write key.

Main functions:

- `is_audio_detected()`: records 1 second and performs RMS thresholding.
- `record_audio(file_path)`: records 5 seconds and writes a mono 16-bit WAV.
- `calculate_water_usage(event_type, duration=5)`: computes fixed or duration-based estimate.
- `update_thingspeak(current_class, total_water)`: maps event and POSTs fields.
- `outputResults()`: prints cumulative usage.
- `monitor_audio()`: orchestrates the continuous loop.

The `if __name__ == "__main__":` block starts `monitor_audio()`.

### `Classify.py`

The inference module.

- `extract_amplitude(file_path)`: loads a source and returns absolute waveform samples.
- `extract_frequency(file_path)`: loads a source and returns absolute FFT magnitudes.
- `pad_or_truncate(data, target_length)`: zero-pads short vectors or takes the prefix of long vectors.
- `classify_amplitude(model_path, audio_path)`: deserializes and predicts an amplitude-stage label index.
- `classify_frequency(model_path, audio_path)`: deserializes and predicts a frequency-stage label index.
- `get_class_label(index, model_type)`: maps output index to a class string.
- `predict()`: orchestrates the two-stage classifier.

The direct-script block calls `predict()` but does not display or persist its result.

### `amplitude_model.pkl`

Serialized amplitude-stage model, loaded by joblib. It accepts an amplitude feature vector reshaped to 1 × 22,050 and is intended to distinguish `ClassA`, `ClassB`, and `ClassC`. The 126,513-byte file is a binary pickle/joblib artifact and should be treated as untrusted executable Python serialization data: only load a file you created or trust.

The training code and dataset used to produce this model are maintained outside this source snapshot.

### `frequency_model.pkl`

Serialized frequency-stage model, loaded only after the amplitude stage predicts `ClassB` or `ClassC`. It accepts a frequency/FFT-magnitude vector reshaped to 1 × 22,050 and maps to `ClassB` or `ClassC`. The 76,137-byte file is binary pickle/joblib data; the training code and dataset are maintained outside this snapshot.

### `Classify/recorded.wav`

Runtime input/output WAV used for classification. It is overwritten by `record_audio()`. The checked-in copy has a 44.1 kHz, mono, 16-bit PCM RIFF/WAVE header and is approximately five seconds.

### `jaiGanesh.txt`

A short personal text:

```text
Jai Ganesh!
Thy lord, please enable me to successfully complete this project...
```

It is not read by source code and has no runtime role.

### `venv/`

The copied environment directory:

- `venv/Include/`: environment include-area for native/build headers or similar environment support.
- `venv/Lib/site-packages/`: an extensive Python library/environment snapshot, including package code and metadata.

The top-level environment layout can be used as a copied environment snapshot; machine-specific activation metadata should be reviewed before reuse.

Package internals are intentionally excluded from the file-by-file project inventory because the request says packages can be ignored.

### `README.md`

This architecture and implementation reference.

## Running the project

The project is Windows-oriented and uses a microphone.

1. Use a Python environment containing the runtime libraries needed by the source and compatible with the serialized model format.
2. Ensure a compatible audio input device is available to `sounddevice`.
3. Install/configure the needed system audio/PortAudio support required by `sounddevice`.
4. Open a terminal in the repository root.
5. Run:

   ```bat
   py driver.py
   ```

6. Stop the process with Ctrl+C.

The source also assumes the ThingSpeak key/channel and class mapping are valid.

No `requirements.txt`, environment lock, model-training script, test suite, or packaged launcher is checked in. In addition to Python packages, native audio support may be required. Package installation specifics are intentionally outside the README's package inventory.

## Configuration points

All major values are constants in [driver.py](driver.py):

- `SAMPLING_RATE`
- `DURATION`
- `THRESHOLD`
- `AUDIO_FILE_PATH`
- `WATER_USAGE_RATES`
- `THINGSPEAK_URL`
- `WRITE_API_KEY`
- `CHANNEL_ID`

Class labels and feature length are in [Classify.py](Classify.py):

- amplitude label order;
- frequency label order;
- `target_length = 22050`;
- model filenames;
- audio path.

Cloud credentials are intended to be externalized in a deployed implementation; `CHANNEL_ID` is included as project configuration but is not used in the POST body.

## Data and format assumptions

- The process's current working directory must be the repository root.
- A default microphone is available and supported.
- `sounddevice` uses float32 mono capture.
- Detection and classifier input are based on 44.1 kHz audio.
- Recorded classifier input is mono 16-bit PCM.
- Librosa can decode the resulting PCM WAV.
- `librosa.load(..., sr=None)` is assumed to preserve or provide features compatible with the trained models.
- Every model vector is exactly 22,050 values after padding/truncation.
- Model index ordering matches `get_class_label()`.
- ThingSpeak write API is reachable from the host.
- The 5-second capture duration is sufficient for trained event characteristics.

## Implementation considerations

### Working-directory dependence

Model and WAV paths are relative. Starting [driver.py](driver.py) from another directory may fail or read/create the wrong files.

### Continuous recording and blocking

The loop blocks while recording and waiting for `sd.wait()`. It uses no thread, queue, ring buffer, overlap, or state machine for robust stream processing.

### RMS threshold alone

RMS is a coarse gate. No silence normalization, noise calibration, band-pass filter, or adaptive threshold is implemented.

### One-second detection, five-second classification

The detection buffer can trigger on brief sound, while the classifier consumes a separate five-second clip. The recorded clip may begin at a different acoustic moment from the trigger.

### WAV conversion risk

Float32 values are scaled to signed 16-bit; the code does not clamp values to `[-1, 1]`, and NumPy casting may produce unexpected values for out-of-range floats.

### Feature mismatch risk

The target length is 22,050 for both amplitude and FFT data, regardless of source duration or sample count. The training feature-generation process is managed outside this source snapshot, so model compatibility should be checked against the producing pipeline.

### Serialized-model compatibility

The `.pkl` files require the matching scikit-learn estimator/joblib stack and potentially exact class implementations and versions. There is no compatibility check or model metadata file.

### Hierarchy of classification and usage

The frequency model is only used for `ClassB`/`ClassC`, and the frequency model maps 0 → `ClassB`, 1 → `ClassC`. No confidence or alternative is recorded.

### Background and finalization logic

The normal `predict()` result is not `Background`, so the end-state branch is defensive. Event classification and usage buffering are not tied to a duration-based activity state machine in this implementation.

### Usage calculation

`calculate_water_usage()` defaults to 5 seconds. It does not measure actual event duration. Repeated 5-second classifications can add repeated estimates. Flushes are fixed.

### Buffer commit behavior

There is no robust loop state for normal usage completion. The buffer is committed only in the background branch after a 9-second wait and no detected audio.

### HTTP reliability

The ThingSpeak update has no timeout, retry, exponential backoff, response/entry validation, or persistent queue.

### Device and model errors

Microphone, decoder, model-load, and prediction handling is local rather than centralized.

### Global state

Usage is process-local and lost on restart; no persistent storage or database is included.

### Direct script behavior

`python Classify.py` invokes `predict()` but does not print the final class.

### Repository/project maturity

There are no automated tests, CI configuration, dependency manifest, training pipeline, logging framework, or deployment packaging visible in the project-specific root.

## Security and privacy considerations

- A ThingSpeak write API key is embedded in [driver.py](driver.py). In production it would be replaced through an environment variable or secret configuration.
- Audio is captured and stored locally in [Classify/recorded.wav](Classify/recorded.wav). A privacy notice and retention policy are appropriate if this is deployed.
- Pickle/joblib files can execute code when loaded; only trusted model artifacts should be opened.
- ThingSpeak traffic and credentials should be handled according to channel/privacy requirements.
- The project may monitor continuously and would  include clear user consent and a visible on/off control in a real deployment.
