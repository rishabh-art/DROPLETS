import os
import librosa
import matplotlib.pyplot as plt
import numpy as np

# Function to generate and save the spectrograms
def generate_spectrogram(audio_path, output_dir, graph_type):
    y, sr = librosa.load(audio_path)
    if graph_type == "frequency":
        S = np.abs(librosa.stft(y))
        plt.imshow(librosa.amplitude_to_db(S, ref=np.max), aspect='auto')
        suffix = "_freq.png"
    elif graph_type == "amplitude":
        plt.plot(y)
        suffix = "_amp.png"

    # Prepare file name
    file_name = os.path.splitext(os.path.basename(audio_path))[0] + suffix
    plt.axis('off')  # No axes for cleaner image
    plt.savefig(os.path.join(output_dir, file_name), bbox_inches='tight', pad_inches=0)
    plt.close()

# Process each audio file to create frequency and amplitude graphs
def process_audio_data():
    for class_dir in ['ClassA', 'ClassB', 'ClassC', 'ClassD']:
        input_class_path = os.path.join('Audio', class_dir)
        freq_output_class_path = os.path.join('Frequency', class_dir)
        amp_output_class_path = os.path.join('Amplitude', class_dir)
        
        os.makedirs(freq_output_class_path, exist_ok=True)
        os.makedirs(amp_output_class_path, exist_ok=True)
        
        for audio_file in os.listdir(input_class_path):
            audio_path = os.path.join(input_class_path, audio_file)
            generate_spectrogram(audio_path, freq_output_class_path, "frequency")
            generate_spectrogram(audio_path, amp_output_class_path, "amplitude")

if __name__ == "__main__":
    process_audio_data()
