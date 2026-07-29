from flask import Flask, render_template, Response, jsonify, send_file
import cv2
from ultralytics import YOLO
import threading
import time
import os
import winsound
import pyttsx3 

import sqlite3
import queue
import face_recognition
import numpy as np
import webbrowser

from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
from reportlab.lib import colors
from datetime import datetime


def play_sound(path):   
    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)

app = Flask(__name__)

engine = pyttsx3.init()
engine.setProperty('rate', 160)

voice_lock = threading.Lock()
last_spoken = {}
VOICE_COOLDOWN = 7

# voice_queue = queue.Queue()
# voice_busy = False

#sound_stop_flag = False
sound_stop_flag = True 

def speak(text):
    with voice_lock:
        engine.stop()
        engine.say(text)
        engine.runAndWait()


def safe_voice(name):
    if "Unknown" in name:
        return

    now = time.time()

    if name in last_spoken:
        if now - last_spoken[name] < VOICE_COOLDOWN:
            return

    last_spoken[name] = now


    threading.Thread(
        target=speak,
        args=(f"{name} detected",),
        daemon=True
    ).start()

def play_alert(path):
    global sound_stop_flag 
    
    sound_stop_flag = False
    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)

    while not sound_stop_flag:
        time.sleep(0.1)
        break
    
def create_pdf():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("SELECT name, label, time, image_path FROM detections")
    rows = c.fetchall()

    if len(rows) == 0:
        print("No data found")
        return None

    data = [["Name", "Label", "Time", "Image Path"]] + rows
    conn.close()

    REPORT_DIR = "D:/DatasetProject/report"
    if not os.path.exists(REPORT_DIR):
        os.makedirs(REPORT_DIR)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file = os.path.join(REPORT_DIR, f"report_{timestamp}.pdf")

    doc = SimpleDocTemplate(file)
    table = Table(data)

    style = TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.darkblue),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('GRID', (0,0), (-1,-1), 1, colors.black),
    ])

    table.setStyle(style)

    from reportlab.platypus import Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet

    styles = getSampleStyleSheet()
    title = Paragraph("<b>Detection Report</b>", styles['Title'])

    doc.build([title, Spacer(1, 20), table])

    return file
    

# MODEL + CAMERA

model = YOLO("D:/DatasetProject/best.pt")
camera = cv2.VideoCapture(0)
time.sleep(2)  # camera warm-up
if not camera.isOpened():
    print("❌ Camera not working")


# GLOBAL STATE

running = {"value": False}
sound_enabled = {"value": True}
detect_thread = None

stats = {
    "mask": 0,
    "no_mask": 0,
    "total": 0,
    "current": "None"
}

frame_global = None

DB_PATH = "detections.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        label TEXT,
        time TEXT,
        image_path TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()


VIDEO_DIR = "D:/DatasetProject/Detected_video"
AUDIO_PATH = "D:/DatasetProject/MaskAudio/alert.wav"

video_writer = None


lock = threading.Lock()


#  VARIABLES

last_log_time = 0

KNOWN_FACES_DIR = "D:/DatasetProject/KnownFaces"

SAVE_FACES_DIR = "detected_faces"
name_last_seen = {}
NAME_DISPLAY_TIME = 7  # seconds
last_state = None
last_sound_time = 0
SOUND_COOLDOWN = 2



if not os.path.exists(SAVE_FACES_DIR):
    os.makedirs(SAVE_FACES_DIR)

if not os.path.exists(KNOWN_FACES_DIR):
    os.makedirs(KNOWN_FACES_DIR)
    print("⚠️ 'known_faces' folder created. Add images inside it.")

known_encodings = []
known_names = []

for file in os.listdir(KNOWN_FACES_DIR):

    if file.lower().endswith((".jpg", ".jpeg", ".png")):   # ✔ FIX ADDED

        path = os.path.join(KNOWN_FACES_DIR, file)

        image = face_recognition.load_image_file(path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_encodings.append(encodings[0])
            name = file.split("_")[0]
            known_names.append(name)
print("✅ Known faces loaded:", known_names)


# CSV LOG

def log_db(name, label, filepath="N/A"):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("""
        INSERT INTO detections (name, label, time, image_path)
        VALUES (?, ?, ?, ?)
    """, (
        name,
        label,
        datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        filepath
    ))

    conn.commit()
    conn.close()

# DETECTION THREAD

last_beep_time_no_mask = 0
last_beep_time_mask = 0

def detect():
    global frame_global, last_log_time, video_writer, last_state

    last_save_time = 0
    SAVE_COOLDOWN = 3

    while True:
        display_name = "Unknown"

        if not running["value"]:
            time.sleep(0.1)
            continue

        if camera is None or not camera.isOpened():
            camera.open(0)
            time.sleep(1)
            
    
            
        success, frame = camera.read()
        if not success:
            continue

        # Video writer
        if video_writer is None:
            if not os.path.exists(VIDEO_DIR):
                os.makedirs(VIDEO_DIR)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = os.path.join(VIDEO_DIR, f"record_{timestamp}.avi")

            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            h, w, _ = frame.shape
            video_writer = cv2.VideoWriter(video_path, fourcc, 20, (w, h))

        results = model.predict(frame, verbose=False)[0]

        local_mask = 0
        local_no_mask = 0
        names_detected = []

        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):

            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)].lower()

            # MASK LOGIC
            if label in ["no_mask", "without_mask"]:
                color = (0, 0, 255)
                is_mask = False
                local_no_mask += 1
            else:
                color = (0, 255, 0)
                is_mask = True
                local_mask += 1

            # SOUND
            if running["value"] and sound_enabled["value"]:
                state = "NO_MASK" if not is_mask else "MASK"
                if state != last_state:
                    if state == "NO_MASK":
                        play_sound(AUDIO_PATH)
                    else:
                        winsound.PlaySound(None, winsound.SND_PURGE)
                        winsound.Beep(600, 1200)
                    last_state = state

            # FACE RECOGNITION 
            final_name ="Unknown"

            if y2 > y1 and x2 > x1:
                face_img = frame[y1:int(y1 + (y2-y1)*0.6), x1:x2]
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

                face_locations = face_recognition.face_locations(rgb_face)
                
                detected_name = "Unknown"
              
                if len(face_locations) > 0:
                    encodings = face_recognition.face_encodings(rgb_face, face_locations)

                    if len(encodings) > 0 and len(known_encodings) > 0:
                        face_encoding = encodings[0]

                        distances = face_recognition.face_distance(known_encodings, face_encoding)
                        best_match = np.argmin(distances)

                        if distances[best_match] < 0.75:
                            name = known_names[best_match]
                            name_last_seen[name] = time.time()
                            safe_voice(name)
                            
                detected_name = "Unknown"
                # NAME STABLE (7 sec)
                for n, t in list(name_last_seen.items()):
                    if time.time() - t <= NAME_DISPLAY_TIME:
                        display_name = n
                    else:
                        del name_last_seen[n]
                        
                if display_name=="Unknown":
                    final_name = "Unknown"
                else:
                    final_name=display_name
                # MASK TAG
                if is_mask:
                    final_name = f"{final_name} (Masked)"
                else:
                    final_name=final_name
                name = final_name

                # SAVE UNKNOWN
                if final_name =="Unknown":
                    if time.time() - last_save_time > SAVE_COOLDOWN:
                        filename = f"Unknown_{int(time.time())}.jpg"
                        filepath = os.path.join(SAVE_FACES_DIR, filename)
                        cv2.imwrite(filepath, face_img)
                        last_save_time = time.time()

            # DISPLAY
            names_detected.append(name)
            display_text = f"{name} | {label} ({conf:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, display_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # LOG
            if time.time() - last_log_time > 2:
                log_db(name, label, "N/A")
                last_log_time = time.time()

        # STATS
        with lock:
            stats["mask"] = local_mask
            stats["no_mask"] = local_no_mask
            stats["total"] = local_mask + local_no_mask
            stats["current"] = ", ".join(set(names_detected)) if names_detected else "None"

        # TIME TEXT 
        now = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        cv2.putText(frame, now, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # VIDEO SAVE 
        if video_writer is not None:
            video_writer.write(frame)

        # FINAL FRAME 
        frame_global = frame

    

# VIDEO STREAM

def generate_frames():
    global frame_global

    while True:
        if frame_global is None:
            time.sleep(0.05)
            continue

        ret, buffer = cv2.imencode('.jpg', frame_global)
        if not ret:
            continue

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')



# ROUTES

@app.route('/')
def index():
    return render_template("index.html")


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start')
def start():
    global detect_thread

    if not running["value"]:
        running["value"] = True

        if detect_thread is None or not detect_thread.is_alive():
            detect_thread = threading.Thread(target=detect, daemon=True)
            detect_thread.start()

    return jsonify({"status": "started"})

@app.route('/pdf')
def generate_pdf():
    file = create_pdf()
    if file:
        return send_file(file, as_attachment=True)
    return jsonify({"status": "No data"})


# PDF REPORT

@app.route('/stop')
def stop():
    global video_writer

    running["value"] = False

    if video_writer is not None:
        video_writer.release()
        video_writer = None


    create_pdf()

    return jsonify({"status": "stopped & pdf generated"})

@app.route('/reset')
def reset():
    global last_spoken, name_last_seen, last_state, last_sound_time

    with lock:
        stats["mask"] = 0
        stats["no_mask"] = 0
        stats["total"] = 0
        stats["current"] = "None"

    name_last_seen.clear()

    last_spoken.clear()

    last_state = None
    last_sound_time = 0

    return jsonify({"status": "FULL RESET DONE"})

@app.route('/speak/<text>')
def speak_api(text):
    threading.Thread(target=speak, args=(text,), daemon=True).start()
    return jsonify({"status": "spoken"})


@app.route('/sound')
def toggle_sound():
    sound_enabled["value"] = not sound_enabled["value"]

    if not sound_enabled["value"]:
        winsound.PlaySound(None, winsound.SND_PURGE)

    return jsonify({
        "sound": sound_enabled["value"],
        "status": "ON" if sound_enabled["value"] else "OFF"
    })

@app.route('/stats')
def get_stats():
    return jsonify(stats)


@app.route('/graph-data')
def graph_data():
    return jsonify({
        "mask": stats["mask"],
        "no_mask": stats["no_mask"]
    })


# EXIT SYSTEM

@app.route('/exit')
def exit_app():
    running["value"] = False

    try:
        camera.release()
        camera = cv2.VideoCapture(0)
        cv2.destroyAllWindows()
    except:
        pass

    os._exit(0)



# MAIN


if __name__ == "__main__":

    url = "http://127.0.0.1:5000"
    webbrowser.open(url)
    app.run(debug=False, threaded=True, use_reloader=False)

