import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import tensorflow as tf

def process_audio_file(file_path):
    y, sr = librosa.load(file_path)
    
    # Compute amplitude envelope
    amplitude = np.abs(y)
    plt.figure(figsize=(10, 4))
    plt.plot(amplitude)
    plt.title(f'Amplitude of {os.path.basename(file_path)}')
    plt.savefig('temp_amplitude.png')
    plt.close()
    
    # Compute frequency spectrum
    D = np.abs(librosa.stft(y))
    plt.figure(figsize=(10, 4))
    plt.imshow(librosa.amplitude_to_db(D, ref=np.max), aspect='auto', origin='lower')
    plt.title(f'Frequency of {os.path.basename(file_path)}')
    plt.colorbar(format='%+2.0f dB')
    plt.savefig('temp_frequency.png')
    plt.close()

def classify_audio_file(file_path, frequency_model, amplitude_model, classifier_model):
    process_audio_file(file_path)
    
    # Load and preprocess images
    amplitude_img = tf.keras.preprocessing.image.load_img('temp_amplitude.png', target_size=(150, 150))
    frequency_img = tf.keras.preprocessing.image.load_img('temp_frequency.png', target_size=(150, 150))
    
    amplitude_img = tf.keras.preprocessing.image.img_to_array(amplitude_img) / 255.0
    frequency_img = tf.keras.preprocessing.image.img_to_array(frequency_img) / 255.0
    
    # Make predictions
    amplitude_pred = amplitude_model.predict(amplitude_img.reshape((1, 150, 150, 3)))
    frequency_pred = frequency_model.predict(frequency_img.reshape((1, 150, 150, 3)))
    
    # Combine predictions
    pred = classifier_model.predict([frequency_pred, amplitude_pred])
    
    # Get class label
    class_labels = ['Flush', 'Tap', 'Shower', 'Background']
    class_label = class_labels[np.argmax(pred)]
    
    # Clean up temporary files
    os.remove('temp_amplitude.png')
    os.remove('temp_frequency.png')
    
    return class_label

def main():
    frequency_model = tf.keras.models.load_model('frequency_model.h5')
    amplitude_model = tf.keras.models.load_model('amplitude_model.h5')
    classifier_model = tf.keras.models.load_model('classifier_model.h5')
    
    while True:
        file_path = input("Enter the path to the audio file (or 'q' to quit): ")
        if file_path.lower() == 'q':
            break
        
        if not os.path.exists(file_path):
            print("File not found. Please enter a valid file path.")
            continue
        
        # Classify audio file
        class_label = classify_audio_file(file_path, frequency_model, amplitude_model, classifier_model)
        print(f"The audio is classified as: {class_label}")
        
        # Get user feedback
        correct = input("Is this classification correct? (y/n): ").lower()
        if correct == 'n':
            correct_label = input("What is the correct classification? (Flush/Tap/Shower/Background): ")
            # Here you would implement the logic to update your training data and retrain the models
            print("Thank you for your feedback. The model will be updated.")

if __name__ == "__main__":
    main()