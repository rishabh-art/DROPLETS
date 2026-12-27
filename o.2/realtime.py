import time
import subprocess
from datetime import datetime

def log_prediction(prediction):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_entry = f"{timestamp}, Prediction: {prediction}\n"
    with open("prediction_log.txt", "a") as log_file:
        log_file.write(log_entry)
    print(log_entry, end="")

def run_realtime():
    while True:
        # Run record.py to record audio
        print("Recording audio...")
        subprocess.run(["python", "record.py"])

        # Run classify.py to classify the recorded audio
        print("Classifying audio...")
        process = subprocess.run(
            ["python", "classify.py"],
            capture_output=True,
            text=True
        )

        # Extract the final class prediction from classify.py output
        for line in process.stdout.splitlines():
            if "Final Prediction:" in line:
                prediction = line.split(":")[1].strip()
                log_prediction(prediction)
                break

        # Wait before recording the next audio
        time.sleep(2)  # adjust as needed for timing

if __name__ == "__main__":
    run_realtime()


