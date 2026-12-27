import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def classify_audio(audio_path):
    # Extract frequency and amplitude graphs
    y, sr = librosa.load(audio_path)
    D = np.abs(librosa.stft(y))
    frequency_graph = librosa.amplitude_to_db(D, ref=np.max)
    amplitude_graph = y

    # Save frequency and amplitude graphs
    plt.figure(figsize=(10, 4))
    plt.imshow(frequency_graph, aspect='auto', origin='lower')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Frequency Graph')
    plt.savefig('Frequency/temp.png')
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(amplitude_graph)
    plt.title('Amplitude Graph')
    plt.savefig('Amplitude/temp.png')
    plt.close()

    # Load models
    frequency_model = tf.keras.models.load_model('frequency_model.h5')
    amplitude_model = tf.keras.models.load_model('amplitude_model.h5')
    classifier_model = tf.keras.models.load_model('classifier_model.h5')

    # Preprocess images
    frequency_img = tf.keras.preprocessing.image.load_img('Frequency/temp.png', target_size=(128, 128))
    amplitude_img = tf.keras.preprocessing.image.load_img('Amplitude/temp.png', target_size=(128, 128))
    frequency_img = tf.keras.preprocessing.image.img_to_array(frequency_img)
    amplitude_img = tf.keras.preprocessing.image.img_to_array(amplitude_img)
    frequency_img = frequency_img / 255.0
    amplitude_img = amplitude_img / 255.0

    # Make predictions
    frequency_output = frequency_model.predict(frequency_img.reshape((1, 128, 128, 3)))
    amplitude_output = amplitude_model.predict(amplitude_img.reshape((1, 128, 128, 3)))
    output = classifier_model.predict([frequency_output, amplitude_output])

    # Get class with highest probability
    class_index = np.argmax(output)
    classes = ['ClassA', 'ClassB', 'ClassC', 'ClassD']
    predicted_class = classes[class_index]

    return predicted_class

def record_audio():
    # Record audio using pyaudio or any other library
    # Save the recorded audio to 'Classify/user_recording.wav'
    pass

def main():
    while True:
        print("1. Record audio")
        print("2. Classify audio")
        print("3. Exit")
        choice = input("Enter your choice: ")

        if choice == "1":
            record_audio()
        elif choice == "2":
            audio_path = 'Classify/user_recording.wav'
            predicted_class = classify_audio(audio_path)
            print(f"Predicted class: {predicted_class}")
            feedback = input("Is the prediction correct? (y/n): ")
            if feedback.lower() == 'n':
                correct_class = input("Enter the correct class: ")
                # Move the audio file to the correct class directory
                os.replace(audio_path, f'Audio/{correct_class}/{os.path.basename(audio_path)}')
                # Retrain the models
                # ...
        elif choice == "3":
            break

if __name__ == "__main__":
    main()