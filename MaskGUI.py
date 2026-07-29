# =========================
# IMPORTS
# =========================
import cv2
from ultralytics import YOLO
import threading
import time
import winsound
import os
import sqlite3
from datetime import datetime
import tkinter as tk
import face_recognition
import numpy as np
import pyttsx3
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import csv
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from queue import Queue

# =========================
# PATHS
# =========================
MODEL_PATH = r"D:\DatasetProject\best.pt"
SOUND_FOLDER = r"D:\DatasetProject\MaskAudio"
DB_PATH = r"D:\DatasetProject\faceMask.db"
ALERT_SOUND = r"D:\DatasetProject\MaskAudio\alert.wav"
MASK_SOUND = r"D:\DatasetProject\MaskAudio\bell.wav"

OUTPUT_FOLDER = r"D:\DatasetProject\Output"
VIDEO_FOLDER = os.path.join(OUTPUT_FOLDER, "MaskVideo")
CSV_FOLDER = os.path.join(OUTPUT_FOLDER, "MaskCSV")
REPORT_FOLDER = os.path.join(OUTPUT_FOLDER, "MaskReport")
CAPTURED_FACES_FOLDER = os.path.join(OUTPUT_FOLDER, "CapturedFaces")

os.makedirs(VIDEO_FOLDER, exist_ok=True)
os.makedirs(CSV_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(CAPTURED_FACES_FOLDER, exist_ok=True)


# =========================
# LOGIN
# =========================
def login_screen():
    login = tk.Tk()
    login.title("Login - Mask System")
    login.geometry("600x350")
    login.configure(bg="#e6e6e6")

    title = tk.Label(login, text="Face Recognization With Mask Detection SYSTEM",
                     font=("Arial", 16, "bold"),
                     bg="#e6e6e6")
    title.pack(pady=15)

    tk.Label(login, text="Username", bg="#e6e6e6").pack(pady=5)
    user = tk.Entry(login, width=25)
    user.pack(ipady=3)

    tk.Label(login, text="Password", bg="#e6e6e6").pack(pady=10)
    pwd = tk.Entry(login, show="*")
    pwd.pack(ipady=3)

    def check_login():
        if user.get() == "admin" and pwd.get() == "1234":
            login.destroy()
            main_app()
        else:
            messagebox.showerror("Error", "Invalid Login")

    tk.Button(login, text="Login", command=check_login,
              bg="#2c2f4a", fg="white").pack(pady=20)

    login.mainloop()
    

# =========================
# MAIN APP
# =========================

class ToggleSwitch(tk.Canvas):
    def __init__(self, master, width=60, height=30, bg_on="#4cd137", bg_off="#dcdde1", command=None):
        super().__init__(master, width=width, height=height, highlightthickness=0, bg=master["bg"])

        self.width = width
        self.height = height
        self.bg_on = bg_on
        self.bg_off = bg_off
        self.command = command
        self.state = False

        self.bind("<Button-1>", self.toggle)
        self.draw()

    def draw(self):
        self.delete("all")

        radius = self.height // 2
        if self.state:
            self.create_oval(2, 2, self.height-2, self.height-2, fill="white", outline="")
            self.create_rectangle(radius, 2, self.width-radius, self.height-2, fill=self.bg_on, outline="")
            self.create_oval(self.width-self.height+2, 2, self.width-2, self.height-2, fill="white", outline="")
        else:
            self.create_oval(2, 2, self.height-2, self.height-2, fill="white", outline="")
            self.create_rectangle(radius, 2, self.width-radius, self.height-2, fill=self.bg_off, outline="")
            self.create_oval(self.width-self.height+2, 2, self.width-2, self.height-2, fill="white", outline="")

    def toggle(self, event=None):
        self.state = not self.state
        self.draw()
        if self.command:
            self.command(self.state)

def main_app():
    root = tk.Tk()
    root.title("Face Mask Detection")
    root.geometry("1100x780")
    root.configure(bg="#1e1e2f")

    header = tk.Frame(root, bg="#2c2f4a")
    header.pack(fill="x")

    tk.Label(header,
             text="FACE RECOGNIZATION WITH MASK DETECTION SYSTEM",
             font=("Arial", 20, "bold"),
             fg="white",
             bg="#2c2f4a").pack(pady=10)

    time_label = tk.Label(header, fg="yellow", bg="#2c2f4a")
    time_label.pack()

    def update_time():
        if not root.winfo_exists():
            return  # Stop if window is closed

        time_label.config(text=datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
        root.after(1000, update_time)

    # def play_sound(sound_path):
    #     if sound_enabled["value"] and os.path.exists(sound_path):
    #         try:
    #             winsound.PlaySound(sound_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
    #         except Exception as e:
    #             print("Sound error:", e)
    # frame_queue = Queue(maxsize=1)

    # DB Connection
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            mask_status TEXT,
            time TEXT,
            image_path TEXT
            
        )
    """)
    conn.commit()
    db_lock = threading.Lock()

    model = YOLO(MODEL_PATH)
    class_names = model.names
    
    engine = pyttsx3.init()
    voice_queue = Queue()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 1.0)
    voices = engine.getProperty('voices')
    # =========================
    # FEMALE VOICE SELECT FIX
    # =========================
    female_found = False

    for voice in voices:
        if "female" in voice.name.lower():
            engine.setProperty('voice', voice.id)
            female_found = True
            print("Female voice selected:", voice.name)
            break

    # fallback if female not found
    if not female_found:
        engine.setProperty('voice', voices[1].id)
        print("Fallback voice selected:", voices[1].name)

        
    sound_queue = Queue()
    sound_enabled = {"value": True}
    
    def voice_worker():
        while True:
            text = voice_queue.get()

            if text is None:
                break
        
            try:
                print("Present:", text)   
                engine.stop()             
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print("Voice error:", e)

            voice_queue.task_done()      
        
    def sound_worker():
        while True:
            sound_path = sound_queue.get()

            if sound_path is None:
                break

            try:
                
                if not os.path.exists(sound_path):
                    print("Sound file missing:", sound_path)
                else:
                    winsound.PlaySound(sound_path, winsound.SND_FILENAME | winsound.SND_ASYNC)

            except Exception as e:
                print("Sound error:", e)

            finally:
                sound_queue.task_done()   
            
    threading.Thread(target=voice_worker, daemon=True).start()   
    threading.Thread(target=sound_worker, daemon=True).start()   
            
    def on_sound_toggle(state):
        sound_enabled["value"] = state
        print("Sound:", "ON" if state else "OFF")
        
    # =========================
    # LOAD KNOWN FACES
    # =========================
    KNOWN_FACES_DIR = r"D:\DatasetProject\KnownFaces"
    known_encodings = []
    known_names = []

    if os.path.exists(KNOWN_FACES_DIR):
        for file in os.listdir(KNOWN_FACES_DIR):
            img_path = os.path.join(KNOWN_FACES_DIR, file)
            img = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(img)
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(os.path.splitext(file)[0])

    run_timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    VIDEO_PATH = os.path.join(VIDEO_FOLDER, f"detections_{run_timestamp}.avi")
    CSV_PATH   = os.path.join(CSV_FOLDER, f"detections_{run_timestamp}.csv")
    PDF_PATH   = os.path.join(REPORT_FOLDER, f"detections_{run_timestamp}.pdf")
    
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Mask Status", "Time", "Image Path"])
    
    sound_state = {
    "mask_time": 0,
    "alert_time": 0
    }
    voice_last_seen = {}  
    mask_last_seen = {}    
    alert_last_seen = {}  
    voice_count = {}         
    MAX_VOICE_REPEAT = 5 
    running = {"value": False}
    app_closed = False
    cap = None
    out_video = None
    last_saved_time = 0
    score_threshold = 0.4

    stats = {"total": 0, "mask": 0, "no_mask": 0}

    video_label = tk.Label(root, bg="black")
    video_label.pack()

    stats_frame = tk.Frame(root, bg="#1e1e2f")
    stats_frame.pack()

    mask_label = tk.Label(stats_frame, text="Mask: 0", fg="green", bg="#1e1e2f")
    mask_label.grid(row=0, column=0, padx=10)

    no_mask_label = tk.Label(stats_frame, text="No Mask: 0", fg="red", bg="#1e1e2f")
    no_mask_label.grid(row=0, column=1, padx=10)

    total_label = tk.Label(stats_frame, text="Total: 0", fg="white", bg="#1e1e2f")
    total_label.grid(row=0, column=2, padx=10)

    compliance_label = tk.Label(stats_frame, text="Compliance: 0%", fg="cyan", bg="#1e1e2f")
    compliance_label.grid(row=0, column=3, padx=10)

    def update_gui(frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(img))
        video_label.configure(image=img)
        video_label.image = img

        mask_label.config(text=f"Mask: {stats['mask']}")
        no_mask_label.config(text=f"No Mask: {stats['no_mask']}")
        total_label.config(text=f"Total: {stats['total']}")

        comp = (stats["mask"] / stats["total"] * 100) if stats["total"] else 0
        compliance_label.config(text=f"Compliance: {comp:.1f}%")

    # =========================
    # DETECTION LOOP
    # =========================
    last_seen = {}

    def detect():
        nonlocal running, cap, out_video, last_saved_time, voice_last_seen, mask_last_seen, alert_last_seen, voice_count
        
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Error: Camera not opened")
            return
        
        time.sleep(0.2)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = 20
        
        width = int(cap.get(3))
        height = int(cap.get(4))
        out_video = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*'XVID'), 20.0, (640, 480))

        frame_mask = 0
        frame_no_mask = 0
        frame_total = 0
        
        seen_this_frame = set()
        

        while running["value"] and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))
            results = model(frame, verbose=False)[0]
            current_faces = []

            for box, score, cls in zip(results.boxes.xyxy.cpu().numpy(),
                                       results.boxes.conf.cpu().numpy(),
                                       results.boxes.cls.cpu().numpy()
            ):
                
                if score < score_threshold:
                    continue
                
                label = class_names[int(cls)]
                label_clean = label.lower().replace(" ", "_").replace("-", "_")

                
                if "without" in label_clean or "no_mask" in label_clean:
                    color = (0, 0, 255)
                elif "with" in label_clean or "mask" in label_clean:
                    color = (0, 255, 0)
                else:
                    color = (255, 255, 0)
                

                x1, y1, x2, y2 = map(int, box)
                label = class_names[int(cls)]
                name = "Unknown"
                face_path = "N/A"
                
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                # =========================
                # FACE RECOGNITION
                # =========================
                face_img = frame[y1:y2, x1:x2]

                if face_img.size != 0 and len(known_encodings) > 0:
                    rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

                    encodings = face_recognition.face_encodings(rgb_face)

                    if len(encodings) > 0:

                        matches = face_recognition.compare_faces(
                            known_encodings,
                            encodings[0]
                        )

                        face_distances = face_recognition.face_distance(
                            known_encodings,
                            encodings[0]
                        )

                        best_match_index = np.argmin(face_distances)

                        if matches[best_match_index] and face_distances[best_match_index] < 0.45:
                            name = known_names[best_match_index]

                # =========================
                # # FIX: duplicate frame counting prevention
                # =========================
                if name not in seen_this_frame:
                    frame_total += 1
                    stats["total"] += 1
                    seen_this_frame.add(name)

                ts = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

                current_time = time.time()

                # =========================
                # VOICE LOGIC (same but safe)
                # =========================
                VOICE_COOLDOWN = 300

                if name != "Unknown":
                    
                    if name not in voice_count:
                        voice_count[name] = 0

                    last_time = voice_last_seen.get(name, 0)

                    if voice_count[name] < MAX_VOICE_REPEAT and (current_time - last_time > VOICE_COOLDOWN):
        
                        voice_queue.put(name)
        
                        voice_last_seen[name] = current_time
                        voice_count[name] += 1   # increase count

                        print(f"{name} spoken {voice_count[name]} times")
                        
                # =========================
                # MASK DETECTION FIX
                # =========================

                if label_clean in ["with_mask", "mask"]:
                
                    frame_mask += 1   # # FIX: frame counter
                    stats["mask"] += 1
                    if current_time - mask_last_seen.get(name, 0) > 3:
                        if sound_enabled["value"] and running["value"]:
                            sound_queue.put(MASK_SOUND)
                        mask_last_seen[name] = current_time

                # =========================
                # NO MASK DETECTION FIX
                # =========================
                elif label_clean in ["without_mask", "no_mask"]:

                    frame_no_mask += 1  # # FIX: frame counter
                    stats["no_mask"] += 1
                    
                    alert_key = f"{name}_no_mask"

                    if current_time - alert_last_seen.get(name, 0) > 1.5:
                        if sound_enabled["value"] and running["value"]:
                            sound_queue.put(ALERT_SOUND)
                        alert_last_seen[name] = current_time
                        
                seen_this_frame.add(name)
                # =========================
                # SAVE FACE IMAGE (SAFE)
                # =========================
                if face_img.size != 0 and (current_time - last_saved_time > 5):

                    ts_img = datetime.now().strftime("%H-%M-%S")
                    filename = f"{name}_{ts_img}.jpg"
                    face_path = os.path.join(CAPTURED_FACES_FOLDER, filename)
                    cv2.imwrite(face_path, face_img)
                    last_saved_time = current_time

                # =========================
                # CSV LOG
                # =========================
                LOG_COOLDOWN = 5
                last_time = last_seen.get(name,0)
                if current_time - last_time > LOG_COOLDOWN:  
                    with open(CSV_PATH, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([name, label, ts, face_path])

                # =========================
                # DATABASE LOG (SAFE)
                # =========================
                    with db_lock:
                        cursor.execute(
                            "INSERT INTO detections VALUES (NULL, ?, ?, ?, ?)",
                            (name, label, ts, face_path)
                        )
                    conn.commit()
                    last_seen[name] = current_time

                # =========================
                # DRAW BOX
                # =========================
                cv2.rectangle(frame, (x1, y1 - 25), (x2, y1), color, -1)
                cv2.putText(
                    frame,
                    f"{name} | {label}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            # =========================
            # UPDATE GUI
            # =========================
            out_video.write(frame)
            root.after(0, update_gui, frame)

            # # FIX: reset per-frame tracking
            seen_this_frame.clear()

        # =========================
        # END CLEANUP
        # =========================
        cap.release()
        out_video.release()

        # # FIX: update final stats properly
        stats["total"] = frame_total
        stats["mask"] = frame_mask
        stats["no_mask"] = frame_no_mask

    
    def generate_pdf():
        if not os.path.exists(CSV_PATH):
            messagebox.showinfo("Info", "No CSV found")
            return
        with open(CSV_PATH, "r") as f:
            data = list(csv.reader(f))
        if len(data) <= 1:
            messagebox.showinfo("Info", "No data to export")
            return

        doc = SimpleDocTemplate(PDF_PATH, pagesize=A4)
        elements = []
        styles = getSampleStyleSheet()
        elements.append(Paragraph("Detection Report", styles["Title"]))
        table = Table(data, colWidths=[80, 100, 150, 150])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.darkblue),
            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('GRID', (0,0), (-1,-1), 1, colors.black)
        ]))
        elements.append(table)
        doc.build(elements)
        messagebox.showinfo("Success", f"PDF Generated at {PDF_PATH}")

    def start():
        if not running["value"]:
            running["value"] = True
            sound_enabled["value"] = True 
            sound_toggle.state = True
            sound_toggle.draw()
            threading.Thread(target=detect, daemon=True).start()

    def stop():
        nonlocal running
        running["value"]= False
        sound_enabled["value"] = False  
        
        sound_toggle.state  = False
        sound_toggle.draw()
        
        while not sound_queue.empty():
            try:
                sound_queue.get_nowait()
            except:
                break
            
        if cap is not None:
            cap.release()

    def exit_app():
        nonlocal running, app_closed
        running["value"] = False
        app_closed = True

        try:
            if cap is not None:
                cap.release()
        except:
            pass

        try:
            cursor.close()
            conn.close()
        except:
            pass

        root.quit()     # stop loop safely
        root.destroy()  # destroy window
    
    def reset_stats():
        stats["total"] = 0
        stats["mask"] = 0
        stats["no_mask"] = 0
        
        voice_last_seen.clear()
        mask_last_seen.clear()
        alert_last_seen.clear()
        voice_count.clear()
 
        # clear CSV
        with open(CSV_PATH, "w") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Mask Status", "Time", "Image Path"])

        # OPTIONAL: clear DB
        with db_lock:
            cursor.execute("DELETE FROM detections")
            conn.commit()

        messagebox.showinfo("Reset", "Full system reset completed")
        

    def toggle_sound():
        sound_enabled["value"] = not sound_enabled["value"]
        status = "ON" if sound_enabled["value"] else "OFF"
        messagebox.showinfo("Sound Status", f"Sound is {status}")

    def view_logs():
        win = tk.Toplevel(root)
        tree = ttk.Treeview(win, columns=("ID","Name","Mask","Time","Path"), show="headings")
        for col in ("ID","Name","Mask","Time","Path"):
            tree.heading(col, text=col)
            tree.column(col, width=120)
        tree.pack(fill="both", expand=True)
        with db_lock:
            cursor.execute("SELECT * FROM detections ORDER BY id DESC")
            for row in cursor.fetchall():
                tree.insert("", tk.END, values=row)

    def show_graph():
        plt.figure(figsize=(6,4))
        plt.bar(["With Mask", "Without Mask"], [stats["mask"], stats["no_mask"]], color=['green', 'red'])
        plt.title("Mask Compliance Statistics")
        plt.show()

    # Buttons
    btn_frame = tk.Frame(root, bg="#1e1e2f")
    btn_frame.pack(pady=10)
    tk.Button(btn_frame, text="START", command=start, width=10, bg="green").grid(row=0, column=0, padx=5)
    tk.Button(btn_frame, text="STOP", command=stop, width=10).grid(row=0, column=1, padx=5)
    tk.Button(btn_frame, text="RESET", command=reset_stats, width=10).grid(row=0, column=2, padx=5)
    tk.Button(btn_frame, text="LOGS", command=view_logs, width=10).grid(row=0, column=4, padx=5)
    tk.Button(btn_frame, text="GRAPH", command=show_graph, width=10).grid(row=0, column=5, padx=5)
    tk.Button(btn_frame, text="PDF", command=generate_pdf, width=10).grid(row=0, column=6, padx=5)
    tk.Button(btn_frame, text="EXIT", command=exit_app, width=10, bg="red", fg="white").grid(row=0, column=7, padx=5)

    sound_frame = tk.Frame(btn_frame, bg="#1e1e2f")
    sound_frame.grid(row=1, column=0, columnspan=8, pady=10)
    tk.Label(sound_frame, text="Sound", fg="white", bg="#1e1e2f").pack()

    sound_toggle = ToggleSwitch(
        sound_frame,
        command=on_sound_toggle
    )
    sound_toggle.pack()
    sound_toggle.state = True
    sound_toggle.draw()
    
    update_time()
    root.mainloop()

if __name__ == "__main__":
    login_screen()
    
    
    
    