from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3
import os
import gc
from datetime import datetime

# Import your AI modules
from listener import load_models as load_audio, analyze_audio_severity
from watcher import load_vision_model as load_vision, analyze_injury_severity

app = Flask(__name__)
CORS(app)

# Database Configuration
DATABASE = 'medical_triage.db'
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize the database schema"""
    conn = get_db_connection()
    cursor = conn.cursor()
    # Patients Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER,
            phone TEXT,
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # Triage Records Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS triage_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            audio_score INTEGER,
            image_score INTEGER,
            final_priority INTEGER,
            transcript TEXT,
            visual_category TEXT,
            security_flags TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients (id)
        )
    ''')
    conn.commit()
    conn.close()

# Initialize DB on startup
init_db()

@app.route('/api/register-patient', methods=['POST'])
def register_patient():
    data = request.json
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO patients (name, age, phone, email) VALUES (?, ?, ?, ?)',
        (data['name'], data['age'], data['phone'], data['email'])
    )
    patient_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return jsonify({"patient_id": patient_id, "message": "Patient registered successfully"})

@app.route('/api/analyze-and-save', methods=['POST'])
def analyze_and_save():
    patient_id = request.form.get('patient_id')
    audio_file = request.files.get('audio')
    image_file = request.files.get('image')

    audio_res = {"audio_triage_score": 5, "transcript": "No audio provided", "security": "N/A"}
    image_res = {"image_triage_score": 5, "top_category": "No image provided", "security": "N/A"}

    # --- 1. PROCESS AUDIO ---
    if audio_file:
        path = os.path.join(UPLOAD_FOLDER, audio_file.filename)
        audio_file.save(path)
        
        model = load_audio()
        audio_res = analyze_audio_severity(path, model)
        
        del model
        gc.collect()

    # --- 2. PROCESS IMAGE ---
    if image_file:
        path = os.path.join(UPLOAD_FOLDER, image_file.filename)
        image_file.save(path)
        
        model = load_vision()
        image_res = analyze_injury_severity(path, model)
        
        del model
        gc.collect()

    # --- 3. SAFETY-FIRST FUSION LOGIC ---
    s_a = audio_res.get('audio_triage_score', 5)
    s_v = image_res.get('image_triage_score', 5)
    
    # MIN logic: If ANY sensor detects a 1 or 2, priority becomes 1 or 2.
    final_priority = min(s_a, s_v)

    # --- 4. SAVE TO DATABASE ---
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO triage_records 
        (patient_id, audio_score, image_score, final_priority, transcript, visual_category, security_flags)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        patient_id, s_a, s_v, final_priority, 
        audio_res.get('transcript'), 
        image_res.get('top_category'),
        f"Audio: {audio_res.get('security')} | Vision: {image_res.get('security')}"
    ))
    conn.commit()
    conn.close()

    return jsonify({
        "status": "success",
        "final_priority": final_priority,
        "details": {
            "transcript": audio_res.get('transcript'),
            "visual_category": image_res.get('top_category')
        }
    })

@app.route('/api/admin/queue', methods=['GET'])
def get_queue():
    """Fetch all triage records joined with patient info for the doctor's view"""
    conn = get_db_connection()
    # Join tables to see WHO is in the queue
    query = '''
        SELECT p.name, p.age, tr.final_priority, tr.transcript, tr.visual_category, tr.created_at
        FROM triage_records tr
        JOIN patients p ON tr.patient_id = p.id
        ORDER BY tr.final_priority ASC, tr.created_at DESC
    '''
    records = conn.execute(query).fetchall()
    conn.close()
    return jsonify([dict(ix) for ix in records])

if __name__ == '__main__':
    app.run(debug=True, port=5000)