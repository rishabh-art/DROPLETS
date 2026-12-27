import sounddevice as sd
import numpy as np
import wave
import time
import os
import requests
from Classify import predict  # Import the predict function from Classify.py

# Step 1: Define water usage rates (liters/second or liters/event)
WATER_USAGE_RATES = {
    "Flush": 3,  # liters per event
    "Tap": 0.1,  # liters per second
    "Shower": 0.15  # liters per second
}

# Step 2: Initialize total water usage
total_water_usage = 0

# Step 3: Configure audio parameters
SAMPLING_RATE = 44100  # Sampling rate in Hz
DURATION = 5  # Duration to capture audio in seconds
THRESHOLD = 0.02  # Amplitude threshold to detect significant sound
AUDIO_FILE_PATH = "Classify/recorded.wav"

# ThingSpeak API details
WRITE_API_KEY = '1WZMKBFL00RHXVOO'
CHANNEL_ID = '2731734'
THINGSPEAK_URL = 'https://api.thingspeak.com/update'

def is_audio_detected():
    """
    Detect if there is significant audio input above a threshold.
    Captures audio for a short duration and calculates the RMS value.
    Returns True if sound is detected, False otherwise.
    """
    print("Listening for audio...")
    
    # Capture audio data
    audio_data = sd.rec(int(SAMPLING_RATE * 1), samplerate=SAMPLING_RATE, channels=1, dtype='float32')
    sd.wait()  # Wait until the recording is finished

    # Calculate the root mean square (RMS) of the audio data
    rms = np.sqrt(np.mean(np.square(audio_data)))
    print(f"RMS Value: {rms}")

    # Compare RMS with the threshold
    return rms > THRESHOLD

def record_audio(file_path):
    """
    Record audio for a fixed duration and save it to a file.
    """
    print("Recording audio...")
    audio_data = sd.rec(int(SAMPLING_RATE * DURATION), samplerate=SAMPLING_RATE, channels=1, dtype='float32')
    sd.wait()  # Wait for the recording to complete

    # Save the audio data to a WAV file
    with wave.open(file_path, 'wb') as wf:
        wf.setnchannels(1)  # Mono audio
        wf.setsampwidth(2)  # 2 bytes per sample
        wf.setframerate(SAMPLING_RATE)
        wf.writeframes((audio_data * 32767).astype(np.int16))

    print(f"Audio recorded and saved to {file_path}")

def calculate_water_usage(event_type, duration=5):
    """
    Calculate water usage based on event type and duration.
    """
    if event_type == "Flush":
        return WATER_USAGE_RATES["Flush"]  # Fixed usage
    else:
        return duration * WATER_USAGE_RATES[event_type]  # Duration-based usage

def update_thingspeak(current_class, total_water):
    """
    Update the ThingSpeak server with the current class and total water usage.
    """
    # Map classes to ThingSpeak field values
    class_mapping = {"Flush": 1, "Tap": 2, "Shower": 3, "Background": 0}
    field1_value = class_mapping.get(current_class, 0)

    data = {
        'api_key': WRITE_API_KEY,
        'field1': field1_value,
        'field2': total_water
    }

    try:
        response = requests.post(THINGSPEAK_URL, data=data)
        if response.status_code == 200:
            print(f"ThingSpeak updated successfully: Class={current_class}, TotalWater={total_water:.2f}L")
        else:
            print(f"Failed to update ThingSpeak: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Error updating ThingSpeak: {e}")

def outputResults():
    """
    Output the total water usage so far.
    """
    global total_water_usage
    print(f"Total Water Usage So Far: {total_water_usage:.2f} liters")

def monitor_audio():
    """
    Main loop to monitor audio, classify sounds, calculate water usage, and update ThingSpeak.
    """
    global total_water_usage
    print("Monitoring audio... Press Ctrl+C to stop.")

    # Ensure the "Classify" directory exists
    os.makedirs("Classify", exist_ok=True)

    try:
        water_usage_in_progress = False
        usage_buffer = 0
        
        while True:
            if is_audio_detected():
                print("Audio detected!")

                # Record the detected audio to a file
                record_audio(AUDIO_FILE_PATH)

                # Classify the recorded audio
                classified_sound = predict()
                print(f"Classified sound as: {classified_sound}")

                # Determine the event type
                if classified_sound == "ClassA":
                    event_type = "Flush"
                elif classified_sound == "ClassB":
                    event_type = "Tap"
                elif classified_sound == "ClassC":
                    event_type = "Shower"
                else:
                    event_type = "Background"

                if event_type == "Background":
                    if water_usage_in_progress:
                        print("Water usage ended. Waiting to confirm...")
                        time.sleep(9)  # Wait for 9 seconds
                        if not is_audio_detected():
                            water_usage_in_progress = False
                            total_water_usage += usage_buffer
                            outputResults()
                            update_thingspeak(event_type, total_water_usage)
                            usage_buffer = 0
                        else:
                            print("Additional water usage detected.")
                    else:
                        print("Background noise detected. No water usage recorded.")
                    continue

                # Water usage detected; update buffer
                water_usage_in_progress = True
                water_usage = calculate_water_usage(event_type)
                usage_buffer += water_usage
                print(f"Buffered Water Usage: {usage_buffer:.2f} liters")
            
            # Pause briefly before the next check
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    monitor_audio()
