import sounddevice as sd
import librosa
import tensorflow as tf
import numpy as np
import os

def record_audio():
    fs = 44100
    duration = 5
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=2)
    sd.wait()
    audio_path = 'Classify/recorded.wav'
    librosa.output.write_wav(audio_path, recording, fs)
    return audio_path

def classify_audio(audio_path):
    freq_model = tf.keras.models.load_model('frequency_model.h5')
    amp_model = tf.keras.models.load_model('amplitude_model.h5')
    combined_model = tf.keras.models.load_model('combined_model.h5')
    
    # Process and classify using models (mock-up)
    # Display the result to the user

if __name__ == "__main__":
    audio_path = record_audio()
    classify_audio(audio_path)
