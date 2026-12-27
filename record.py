# classify.py
import os
import librosa
import numpy as np
import sounddevice as sd
import wavio
import tensorflow as tf
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import messagebox, StringVar, ttk
from datetime import datetime
import pyaudio  # Added to handle audio device selection

# Constants and directories
classes = ["ClassA", "ClassB", "ClassC", "ClassD"]
model = load_model("audio_classification_model.h5")
classify_dir = "Classify"
spectrogram_dir = "spectrogram"
if not os.path.exists(classify_dir):
    os.makedirs(classify_dir)
if not os.path.exists(spectrogram_dir):
    os.makedirs(spectrogram_dir)

# Audio Recorder class to handle microphone device selection
class AudioRecorder:
    def __init__(self, root):
        self.chunk = 1024
        self.format = pyaudio.paInt16
        self.channels = 1
        self.rate = 44100
        self.record_seconds = 5
        self.p = pyaudio.PyAudio()

        self.label = tk.Label(root, text="Select Input Device:")
        self.label.pack()
        
        self.device_var = tk.IntVar()
        self.device_dropdown = ttk.Combobox(root, textvariable=self.device_var)
        self.device_dropdown['values'] = self.list_input_devices()
        self.device_dropdown.pack()
        
        self.input_device_index = None  # Initialize device index

    def list_input_devices(self):
        device_list = []
        device_count = self.p.get_device_count()
        for i in range(device_count):
            info = self.p.get_device_info_by_index(i)
            if info['maxInputChannels'] > 0:
                device_list.append((i, info['name']))
        return [f"{i}: {name}" for i, name in device_list]

    def set_device_index(self):
        device_info = self.device_var.get().split(":")
        self.input_device_index = int(device_info[0])

# Function to create spectrogram from recorded audio and save it uniquely
def create_spectrogram(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    spect = librosa.feature.melspectrogram(y=y, sr=sr)
    log_spect = librosa.power_to_db(spect, ref=np.max)
    log_spect = np.resize(log_spect, (128, 128))

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    spect_path = os.path.join(spectrogram_dir, f"spectrogram_{timestamp}.npy")
    np.save(spect_path, log_spect)

    return log_spect.reshape(1, 128, 128, 1)

# Function to record audio using selected device
def record_audio(recorder, filename="recorded_audio.wav", duration=3, fs=44100):
    recorder.set_device_index()
    print("Recording...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, device=recorder.input_device_index)
    sd.wait()
    wavio.write(os.path.join(classify_dir, filename), recording, fs, sampwidth=2)
    print("Recording complete.")

# Function to classify audio and show confidence
def classify_audio(recorder):
    file_path = os.path.join(classify_dir, "recorded_audio.wav")
    create_spectrogram(file_path)
    spectrogram = create_spectrogram(file_path)
    prediction = model.predict(spectrogram)
    predicted_class = classes[np.argmax(prediction)]
    confidence = prediction[0][np.argmax(prediction)]
    show_result(predicted_class, confidence, prediction, spectrogram)

# Function to display results and prompt for feedback
def show_result(predicted_class, confidence, prediction_probs, spectrogram):
    # ... (same as in previous code)
    pass

# Tkinter GUI setup
root = tk.Tk()
root.title("Audio Classifier")
root.geometry("300x250")

recorder = AudioRecorder(root)  # Initialize AudioRecorder for device selection
record_button = tk.Button(root, text="Record Audio", command=lambda: [record_audio(recorder), classify_audio(recorder)])
record_button.pack(pady=20)

root.mainloop()
