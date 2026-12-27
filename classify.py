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
from tkinter import messagebox, ttk
from datetime import datetime
import subprocess  # To call model.py

# Constants and directories
classes = ["ClassA", "ClassB", "ClassC", "ClassD"]
model = load_model("audio_classification_model.h5")
classify_dir = "Classify"
spectrogram_dir = "spectrogram"
audio_dir = "Audio"  # Directory containing class folders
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
    show_result(predicted_class, confidence, prediction, spectrogram, file_path)

# Function to display results and prompt for feedback
def show_result(predicted_class, confidence, prediction_probs, spectrogram, file_path):
    def retrain_model(selected_class, spectrogram):
        true_class_index = classes.index(selected_class)
        
        X_train = spectrogram  # The spectrogram of the current sample
        y_train = tf.keras.utils.to_categorical([true_class_index], num_classes=4)
        
        # Reinitialize and compile a new optimizer
        new_optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=new_optimizer, loss='categorical_crossentropy')
        
        # Train model on this single example with low epochs
        model.fit(X_train, y_train, epochs=1, verbose=0)
        model.save("audio_classification_model.h5")
        feedback_window.destroy()
        messagebox.showinfo("Feedback", "Thank you! Model updated with the correct label.")

    def save_incorrect_audio(selected_class, file_path):
        # Determine correct class directory path
        class_dir = os.path.join(audio_dir, selected_class)
        if not os.path.exists(class_dir):
            os.makedirs(class_dir)

        # Generate a unique name for the new file
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        new_file_name = f"{selected_class}_{timestamp}.wav"
        new_file_path = os.path.join(class_dir, new_file_name)

        # Copy the recorded audio to the correct class folder
        os.rename(file_path, new_file_path)

        # Retrain the model after saving the audio
        print("Retraining model...")
        subprocess.run(["python", "model.py"])  # Call model.py to retrain

    root.withdraw()  # Hide main window
    feedback_window = tk.Toplevel(root)
    tk.Label(feedback_window, text=f"Predicted: {predicted_class}\nConfidence: {confidence:.2f}").pack()
    
    # Ask user if the prediction is correct
    tk.Label(feedback_window, text="Is this prediction correct?").pack()
    var = tk.StringVar(value="Yes")
    tk.Radiobutton(feedback_window, text="Yes", variable=var, value="Yes").pack()
    tk.Radiobutton(feedback_window, text="No", variable=var, value="No").pack()
    
    # Dropdown for selecting correct class if prediction is incorrect
    selected_class = tk.StringVar()
    
    def on_submit():
        if var.get() == "No":
            tk.Label(feedback_window, text="Select correct class:").pack()
            class_menu = ttk.Combobox(feedback_window, textvariable=selected_class, values=classes)
            class_menu.pack()
            
            def submit_correct_class():
                save_incorrect_audio(selected_class.get(), file_path)  # Save to correct folder
                retrain_model(selected_class.get(), spectrogram)  # Retrain with correct label
                
            tk.Button(feedback_window, text="Submit Correct Class", command=submit_correct_class).pack()
        else:
            feedback_window.destroy()

    tk.Button(feedback_window, text="Submit Feedback", command=on_submit).pack()

# Tkinter GUI setup
root = tk.Tk()
root.title("Audio Classifier")
root.geometry("300x200")

record_button = tk.Button(root, text="Record Audio", command=lambda: [record_audio(), classify_audio()])
record_button.pack(pady=20)

root.mainloop()
