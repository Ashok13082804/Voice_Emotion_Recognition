import sys
import os

# Add the project directory to sys.path
sys.path.append("/Users/ashokkumars/Desktop/voice_emotion_recognition")

from processing import process_audio

# The file that was failing earlier (MP4 format but .wav extension)
test_file = "/Users/ashokkumars/Desktop/voice_emotion_recognition/static/uploads/052aadf3ba46fb54_recording.wav"

if not os.path.exists(test_file):
    print(f"Error: Test file {test_file} not found.")
    sys.exit(1)

print(f"Processing {test_file}...")
result = process_audio(test_file)

if result['error']:
    print(f"Verification Failed: {result['error']}")
else:
    print("Verification Successful!")
    print(f"Transcribed Text: {result['text']}")
    print(f"Emotion: {result['emotion']} (Confidence: {result['confidence']}%)")
