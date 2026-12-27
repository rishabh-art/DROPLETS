import pyaudio
import wave
import tkinter as tk
from tkinter import ttk
import time
import os  # Import os to handle directory creation

class AudioRecorder:
    def __init__(self):
        self.chunk = 1024
        self.format = pyaudio.paInt16
        self.channels = 1
        self.rate = 44100
        self.record_seconds = 5
        self.p = pyaudio.PyAudio()
        
        self.root = tk.Tk()
        self.root.title("Sound Recorder")
        
        self.label = tk.Label(self.root, text="Select Sound Type:")
        self.label.pack()
        
        self.sound_type = tk.StringVar()
        self.sound_type.set("Tap")
        
        # Updated dropdown values to include 'Background'
        self.dropdown = ttk.Combobox(self.root, textvariable=self.sound_type)
        self.dropdown['values'] = ("Tap", "Flush", "Shower", "Background")  # New option added
        self.dropdown.pack()
        
        self.record_button = tk.Button(self.root, text="Record", command=self.record)
        self.record_button.pack()
        
        self.list_input_devices()  # List available input devices
        self.input_device_index = int(input("Select input device index: "))  # Prompt user to select device
        
        self.root.mainloop()

    def list_input_devices(self):
        device_count = self.p.get_device_count()
        print("Available audio input devices:")
        for i in range(device_count):
            info = self.p.get_device_info_by_index(i)
            if info['maxInputChannels'] > 0:  # Only list input devices
                print(f"{i}: {info['name']}")

    def record(self):
        frames = []
        stream = self.p.open(format=self.format,
                             channels=self.channels,
                             rate=self.rate,
                             input=True,
                             input_device_index=self.input_device_index,  # Use selected input device
                             frames_per_buffer=self.chunk)
        
        print("Recording...")
        for _ in range(0, int(self.rate / self.chunk * self.record_seconds)):
            data = stream.read(self.chunk)
            frames.append(data)
        print("Finished recording.")
        
        stream.stop_stream()
        stream.close()
        
        # Determine the subdirectory based on the selected sound type
        sound_type = self.sound_type.get()
        if sound_type == "Flush":
            subdirectory = "ClassA"
        elif sound_type == "Tap":
            subdirectory = "ClassB"
        elif sound_type == "Shower":
            subdirectory = "ClassC"
        elif sound_type == "Background":
            subdirectory = "ClassD"  # New subdirectory for Background
        else:
            print("Unknown sound type.")
            return
        
        # Create the main audio directory if it doesn't exist
        main_directory = "audio"
        if not os.path.exists(main_directory):
            os.makedirs(main_directory)
        
        # Create the specific class subdirectory if it doesn't exist
        class_directory = os.path.join(main_directory, subdirectory)
        if not os.path.exists(class_directory):
            os.makedirs(class_directory)
        
        # Save the audio file in the appropriate subdirectory
        filename = f"{sound_type}_{int(time.time())}.wav"
        filepath = os.path.join(class_directory, filename)
        
        wf = wave.open(filepath, 'wb')
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.p.get_sample_size(self.format))
        wf.setframerate(self.rate)
        wf.writeframes(b''.join(frames))
        wf.close()

if __name__ == "__main__":
    AudioRecorder()
