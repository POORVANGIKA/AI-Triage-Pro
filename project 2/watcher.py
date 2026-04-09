import exifread
from transformers import pipeline
from PIL import Image
import warnings
import os
import gc  # Garbage Collector to free RAM

warnings.filterwarnings("ignore")

def load_vision_model():
    print("Loading Vision AI... (CLIP Model)")
    # Using the patch32 version as it is the most memory-efficient CLIP model
    return pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")

def check_watermarks_and_metadata(image_path):
    try:
        with open(image_path, 'rb') as f:
            tags = exifread.process_file(f)
        camera_make = tags.get('Image Make')
        if not camera_make:
            return "VERIFICATION_WARNING: No Camera Metadata (Possible Synthetic)"
        return "METADATA_CLEAN"
    except:
        return "METADATA_UNREADABLE"

def analyze_injury_severity(image_path, vision_model):
    print(f"--- Processing Image: {image_path} ---")
    
    # 1. Security Check
    security_status = check_watermarks_and_metadata(image_path)
    print(f"Security Check: {security_status}")

    try:
        # Open and resize image slightly to save processing power
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((512, 512)) 
    except FileNotFoundError:
        print(f"Error: Could not find '{image_path}'.")
        # Return dummy data to prevent crash
        return {"top_category": "NOT_FOUND", "image_triage_score": 5, "security": "FILE_ERROR"}

    # 2. Vision Categories
    categories = [
        "a digital watermark or logo",
        "an AI generated illustration",
        "severe bleeding and trauma",
        "a deep cut or wound",
        "a minor scrape or bruise",
        "healthy skin"
    ]

    print("Analyzing pixels...")
    results = vision_model(img, candidate_labels=categories)
    
    top_label = results[0]['label']
    confidence = results[0]['score']

    # 3. Triage Mapping
    score_mapping = {
        "severe bleeding and trauma": 1,
        "a deep cut or wound": 2,
        "a minor scrape or bruise": 3,
        "healthy skin": 5
    }
    
    # 4. Handle Security Alerts (Pixel-based)
    if "watermark" in top_label or "AI" in top_label:
        print(f"🛑 SECURITY ALERT: Image failed authenticity test ({top_label}).")
        return {"top_category": "SECURITY_VOID", "image_triage_score": 0, "security": "FAILED_PIXEL_SCAN"}

    image_triage_score = score_mapping.get(top_label, 5)
    
    print(f"✅ ANALYSIS COMPLETE")
    print(f"Visual Category: {top_label}")
    print(f"Image Triage Score: {image_triage_score}/5\n")
    
    # 5. Force memory cleanup
    del img
    gc.collect()

    # RETURN THE COMPLETE DICTIONARY (Fixed the 'security' key bug)
    return {
        "top_category": top_label, 
        "image_triage_score": image_triage_score,
        "security": security_status
    }

if __name__ == "__main__":
    classifier = load_vision_model()
    test_image_file = "watcher.jpg" 
    if os.path.exists(test_image_file):
        analyze_injury_severity(test_image_file, classifier)
    else:
        print(f"File {test_image_file} not found.")