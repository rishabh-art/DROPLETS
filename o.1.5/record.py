import sounddevice as sd
import numpy as np
import wave

def record_audio(filename, duration=5):
    fs = 44100  # Sample rate
    print("Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float64')
    sd.wait()  # Wait until recording is finished
    print("Recording finished.")
    
    # Save as .wav file
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(fs)
        wf.writeframes((audio * 32767).astype(np.int16))

if __name__ == "__main__":
    record_audio('Classify/recorded.wav')