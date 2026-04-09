import whisper
import pandas as pd
import librosa
import numpy as np
import warnings
import os

# 1. Setup paths and suppress warnings
warnings.filterwarnings("ignore")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "medical_data.csv")

def load_models():
    """Loads the Tiny Whisper model to ensure low RAM usage."""
    print("🚀 Initializing Ultra-Light Audio AI (Tiny-Whisper)...")
    # Tiny is the most memory-efficient model available
    return whisper.load_model("tiny")

def check_voice_authenticity(audio_path):
    """Detects synthetic voices using spectral variance analysis."""
    try:
        # Load small segment to save RAM
        y, sr = librosa.load(audio_path, duration=3)
        # Calculate Spectral Centroid variance
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        variance = np.var(spectral_centroids)
        
        # Human speech is naturally 'messy' (high variance)
        if variance < 500000:
            return "VERIFICATION_WARNING: Possible Synthetic Speech"
        return "VOICE_AUTHENTIC"
    except Exception:
        return "VOICE_SCAN_UNAVAILABLE"

def analyze_audio_severity(audio_path, speech_model):
    print(f"\n--- Processing Audio: {audio_path} ---")
    
    # 1. Run Security Check
    print("Performing Acoustic Fingerprinting...")
    security_status = check_voice_authenticity(audio_path)
    
    # 2. Transcribe
    print("Transcribing with Whisper...")
    result = speech_model.transcribe(audio_path)
    transcript = result["text"].strip().lower()
    
    # 3. Load Medical Dataset (The 500-entry CSV)
    audio_triage_score = 5  # Default to non-urgent
    detected_condition = "None"
    
    if os.path.exists(CSV_PATH):
        try:
            df = pd.read_csv(CSV_PATH)
            # Create a dictionary for fast lookup
            medical_lookup = dict(zip(df.condition.str.lower(), df.score))
            
            # Sort by urgency (check Score 1 items first)
            for condition, score in sorted(medical_lookup.items(), key=lambda x: x[1]):
                if condition in transcript:
                    audio_triage_score = score
                    detected_condition = condition
                    break
        except Exception as e:
            print(f"⚠️ Dataset Error: {e}")
    else:
        print(f"❌ Critical Error: {CSV_PATH} not found!")

    # 4. Results Output
    print("-" * 30)
    print(f"🎙️  TRANSCRIPT: \"{transcript}\"")
    print(f"🛡️  SECURITY:   {security_status}")
    print(f"🏥  CONDITION:  {detected_condition.upper()}")
    print(f"🔢  TRIAGE SCORE: {audio_triage_score}/5")
    print("-" * 30)
    
    return {
        "transcript": transcript,
        "audio_triage_score": audio_triage_score,
        "security": security_status
    }

if __name__ == "__main__":
    # Standard test file name
    test_file = "test_all.mp3.mp4"
    
    if os.path.exists(test_file):
        model = load_models()
        analyze_audio_severity(test_file, model)
    else:
        print(f"❌ File {test_file} not found in {BASE_DIR}")