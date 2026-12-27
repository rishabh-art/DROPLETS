# classify.py
import os
import librosa
import numpy as np
import sounddevice as sd
import wavio
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
import tkinter as tk
from tkinter import messagebox, StringVar
from datetime import datetime

# Constants and directories
classes = ["ClassA", "ClassB", "ClassC", "ClassD"]
model = load_model("audio_classification_model.h5")
classify_dir = "Classify"
spectrogram_dir = "spectrogram"
if not os.path.exists(classify_dir):
    os.makedirs(classify_dir)
if not os.path.exists(spectrogram_dir):
    os.makedirs(spectrogram_dir)

# Function to create spectrogram from recorded audio and save it uniquely
def create_spectrogram(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    spect = librosa.feature.melspectrogram(y=y, sr=sr)
    log_spect = librosa.power_to_db(spect, ref=np.max)
    log_spect = np.resize(log_spect, (128, 128))

    # Save spectrogram with unique timestamp-based name
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    spect_path = os.path.join(spectrogram_dir, f"spectrogram_{timestamp}.npy")
    np.save(spect_path, log_spect)

    return log_spect.reshape(1, 128, 128, 1)

# Record audio function
def record_audio(filename="recorded_audio.wav", duration=3, fs=44100):
    print("Recording...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    wavio.write(os.path.join(classify_dir, filename), recording, fs, sampwidth=2)
    print("Recording complete.")

# Function to classify audio and show confidence
def classify_audio():
    file_path = os.path.join(classify_dir, "recorded_audio.wav")
    spectrogram = create_spectrogram(file_path)
    prediction = model.predict(spectrogram)
    predicted_class = classes[np.argmax(prediction)]
    confidence = prediction[0][np.argmax(prediction)]
    show_result(predicted_class, confidence, prediction, spectrogram)

# Function to display results and prompt for feedback
def show_result(predicted_class, confidence, prediction_probs, spectrogram):
    def adjust_weights(feedback_score, spectrogram, actual_class):
        # Use custom loss weights based on feedback
        actual_class_index = classes.index(actual_class)
        feedback_multiplier = feedback_score / 10  # Scale to -1 to 1
        weight = max(0.5, 1 + feedback_multiplier)  # Ensure non-zero weight

        # Create weighted labels for custom feedback training
        y_train = tf.keras.utils.to_categorical([actual_class_index], num_classes=4) * weight
        
        # Compile model with normal learning rate
        model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy')
        
        # Train model with this feedback-adjusted loss
        model.fit(spectrogram, y_train, epochs=1, verbose=0)
        
        # Save the updated model
        model.save("audio_classification_model.h5")
        feedback_window.destroy()
        messagebox.showinfo("Feedback", "Thank you! Model updated.")

    # Tkinter window for feedback
    root.withdraw()
    feedback_window = tk.Toplevel(root)
    tk.Label(feedback_window, text=f"Predicted: {predicted_class}\nConfidence: {confidence:.2f}").pack()

    # Dropdown for actual class selection
    actual_class_var = StringVar(feedback_window)
    actual_class_var.set(predicted_class)  # Default value
    tk.Label(feedback_window, text="Select actual class (if different):").pack()
    tk.OptionMenu(feedback_window, actual_class_var, *classes).pack()

    # Slider for feedback
    tk.Label(feedback_window, text="Rate the prediction accuracy (-10 to 10):").pack()
    feedback_scale = tk.Scale(feedback_window, from_=-10, to=10, orient="horizontal")
    feedback_scale.pack()
    
    # Submit feedback with correct class and score
    tk.Button(feedback_window, text="Submit Feedback", command=lambda: adjust_weights(feedback_scale.get(), spectrogram, actual_class_var.get())).pack()

# Tkinter GUI setup
root = tk.Tk()
root.title("Audio Classifier")
root.geometry("300x200")

record_button = tk.Button(root, text="Record Audio", command=lambda: [record_audio(), classify_audio()])
record_button.pack(pady=20)

root.mainloop()
