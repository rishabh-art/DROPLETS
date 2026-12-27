# DROPLETS v6.o

## Scope

`v6.o` contains the implementation subversions. Model training/export code is distributed unevenly across copies, so `.pkl`/runtime compatibility should be resolved by comparing adjacent subdirectories.

## Subversions

- o.1: amplitude/frequency `.pkl` hierarchical classifier.
- o.1.5: closely related iteration/copy.
- o.2: continuous subprocess record/classify loop.
- o.3: integrated live monitor, usage, and ThingSpeak.
- o.3_ADAPTED: adapted usage constants.
- o.3E: single Thingspeak payload.

## Intended progression

o.1 establishes features/models. o.2 establishes repeated execution. o.3 establishes the intended end-device loop and cloud reporting. Adapted/experimental copies change constants or isolate only HTTP.
