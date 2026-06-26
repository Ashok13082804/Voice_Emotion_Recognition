from pydub import AudioSegment
import sys

try:
    audio = AudioSegment.from_file("/Users/ashokkumars/Desktop/voice_emotion_recognition/static/uploads/052aadf3ba46fb54_recording.wav")
    print("Successfully read with pydub")
    audio.export("test_out.wav", format="wav")
    print("Successfully exported to wav")
except Exception as e:
    print(f"Error: {e}")
