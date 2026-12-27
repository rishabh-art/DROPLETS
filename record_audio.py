import os
import sounddevice as sd
import wavio

DATA_DIR = "Data"
DURATION = 5  # Duration of each recording in seconds
SAMPLE_RATE = 44100  # Sample rate in Hz

def record_audio(category, filename):
    os.makedirs(os.path.join(DATA_DIR, category), exist_ok=True)
    print(f"Recording {DURATION} seconds of audio for category '{category}'. Speak now...")
    recording = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()  # Wait until recording is finished
    filepath = os.path.join(DATA_DIR, category, f"{filename}.wav")
    wavio.write(filepath, recording, SAMPLE_RATE, sampwidth=2)
    print(f"Saved recording to {filepath}")

if __name__ == "__main__":
    category = input("Enter category (e.g., Flush, Tap, Shower, Background): ")
    filename = input("Enter filename (without extension): ")
    record_audio(category, filename)
