import os
import gc
import warnings
# Importing your verified functions
from listener import load_models as load_audio, analyze_audio_severity
from watcher import load_vision_model as load_vision, analyze_injury_severity

warnings.filterwarnings("ignore")

def print_banner(text):
    print("\n" + "═"*60)
    print(f" {text.center(58)} ")
    print("═"*60)

def main():
    print_banner("🚑 TRIAGENET v2.0: MULTIMODAL DISPATCH")

    # --- PHASE 1: AUDIO (Listener) ---
    # Sequential loading manages your RAM footprint
    a_model = load_audio()
    audio_file = "test_all.mp3.mp4" 
    
    a_res = {"audio_triage_score": 5, "security": "UNKNOWN", "transcript": "N/A"}
    if os.path.exists(audio_file):
        a_res = analyze_audio_severity(audio_file, a_model)
    
    del a_model
    gc.collect() 
    print("✅ Audio resources released.")

    # --- PHASE 2: VISION (Watcher) ---
    v_model = load_vision()
    image_file = "watcher.jpg"
    
    v_res = {"image_triage_score": 5, "security": "UNKNOWN", "top_category": "N/A"}
    if os.path.exists(image_file):
        v_res = analyze_injury_severity(image_file, v_model)
    
    del v_model
    gc.collect()
    print("✅ Vision resources released.")

    # --- PHASE 3: THE FINAL SCORE (Weighted Fusion Logic) ---
    # Retrieve security status safely
    sec_a = a_res.get('security', 'UNKNOWN')
    sec_v = v_res.get('security', 'UNKNOWN')

    # Trust Factors: If a warning is found, that sensor's weight is reduced
    w_a = 0.2 if "WARNING" in str(sec_a) else 1.0
    w_v = 0.2 if "WARNING" in str(sec_v) else 1.0
    
    s_a = a_res.get('audio_triage_score', 5)
    s_v = v_res.get('image_triage_score', 5)
    
    # Mathematical Fusion: Weighted Average
    final_score = round((w_a * s_a + w_v * s_v) / (w_a + w_v))

    # --- FINAL DISPATCH REPORT ---
    print("\n" + "█"*60)
    print(" 🏁  FINAL INTEGRATED DISPATCH REPORT".center(60))
    print("█"*60)
    print(f" 🎙️  AUDIO STATUS  : {sec_a}")
    print(f" 👁️  VISION STATUS : {sec_v}")
    print(f" 📝  TRANSCRIPT    : \"{a_res.get('transcript', 'None')[:50]}...\"")
    print(f" 🏷️  VISUAL TYPE   : {v_res.get('top_category', 'None')}")
    print("-" * 60)
    print(f" 🚨  INTEGRATED TRIAGE SCORE : {final_score} / 5")
    
    if final_score <= 2:
        print(" 📢  ACTION: **PRIORITY 1** - IMMEDIATE AMBULANCE DISPATCH")
    else:
        print(" 📢  ACTION: **STABLE** - ADVISE WALK-IN CLINIC")
    print("█"*60 + "\n")

if __name__ == "__main__":
    main()