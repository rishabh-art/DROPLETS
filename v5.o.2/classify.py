import os
import tensorflow as tf
import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from PIL import Image  # For RGB conversion

def record_audio(file_path, duration=5, fs=44100):
    print("Recording...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=2)
    sd.wait()
    sf.write(file_path, recording, fs)
    print("Recording complete.")

def create_temp_graphs(file_path):
    y, sr = librosa.load(file_path)
    freq_file = 'temp_freq.png'
    amp_file = 'temp_amp.png'
    
    # Frequency Graph
    D = np.abs(librosa.stft(y))
    plt.figure()
    plt.imshow(librosa.amplitude_to_db(D, ref=np.max), aspect='auto', origin='lower')
    plt.savefig(freq_file)
    plt.close()
    
    # Amplitude Graph
    amplitude = np.abs(y)
    plt.figure()
    plt.plot(amplitude)
    plt.savefig(amp_file)
    plt.close()
    
    return freq_file, amp_file

def preprocess_image(image_path, target_size=(150, 150)):
    """Load an image, ensure RGB format, resize, and normalize."""
    image = Image.open(image_path).convert("RGB")  # Ensure it's RGB
    image = image.resize(target_size)
    image_array = np.array(image) / 255.0  # Normalize to [0, 1]
    return np.expand_dims(image_array, axis=0)  # Add batch dimension

def classify_sound():
    classifier_model = tf.keras.models.load_model('classifier_model.h5')
    frequency_model = tf.keras.models.load_model('frequency_model.h5')
    amplitude_model = tf.keras.models.load_model('amplitude_model.h5')
    
    # Record and save audio file for classification
    file_path = os.path.join('Classify', 'recorded.wav')
    record_audio(file_path)
    freq_file, amp_file = create_temp_graphs(file_path)
    
    # Preprocess images to RGB and target size for model input
    freq_image = preprocess_image(freq_file)
    amp_image = preprocess_image(amp_file)
    
    # Get predictions from frequency and amplitude models
    freq_prediction = frequency_model.predict(freq_image)
    amp_prediction = amplitude_model.predict(amp_image)
    
    # Combine predictions and classify
    combined_prediction = classifier_model.predict([freq_prediction, amp_prediction])
    classes = ['ClassA', 'ClassB', 'ClassD']
    predicted_class = classes[np.argmax(combined_prediction)]
    print("Predicted class:", predicted_class)

    # Clean up temporary files
    os.remove(freq_file)
    os.remove(amp_file)

    # Collect feedback
    feedback = input("Was the prediction correct? (y/n): ")
    if feedback.lower() == 'n':
        correct_class = input(f"Enter correct class ({'/'.join(classes)}): ")
        correct_path = os.path.join('Audio', correct_class, os.path.basename(file_path))
        os.rename(file_path, correct_path)

if __name__ == "__main__":
    classify_sound()
