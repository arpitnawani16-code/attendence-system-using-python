import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import tkinter as tk
from tkinter import simpledialog
import csv

# -------------------------------
# Configuration
# -------------------------------
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"

if not os.path.exists(KNOWN_FACES_DIR):
    os.makedirs(KNOWN_FACES_DIR)

# Keep track of users already marked present
present_today = set()

# -------------------------------
# Load known faces
# -------------------------------
def load_known_faces():
    encodings = []
    names = []
    for file in os.listdir(KNOWN_FACES_DIR):
        path = os.path.join(KNOWN_FACES_DIR, file)
        img = face_recognition.load_image_file(path)
        encode = face_recognition.face_encodings(img)
        if encode:
            encodings.append(encode[0])
            names.append(os.path.splitext(file)[0])
    return encodings, names

known_encodings, known_names = load_known_faces()

# -------------------------------
# Initialize attendance CSV
# -------------------------------
def initialize_attendance():
    today = datetime.now().strftime("%Y-%m-%d")
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Status"])
        for name in known_names:
            writer.writerow([name, today, "Absent"])

initialize_attendance()

# -------------------------------
# Mark attendance
# -------------------------------
def mark_attendance(name):
    if name in present_today:
        return
    today = datetime.now().strftime("%Y-%m-%d")
    # Read existing CSV
    rows = []
    with open(ATTENDANCE_FILE, "r", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    # Update Present for detected user
    for row in rows:
        if row[0] == name and row[1] == today:
            row[2] = "Present"
    # Write back CSV
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    present_today.add(name)
    print(f"Attendance marked: {name}")

# -------------------------------
# Register new face
# -------------------------------
def register_face(face_img):
    global known_encodings, known_names

    root = tk.Tk()
    root.withdraw()  # Hide main window

    name = simpledialog.askstring("New Face Detected", "Enter name for new face:")
    root.destroy()

    if not name:
        name = f"Person_{len(known_names)+1}"

    save_path = os.path.join(KNOWN_FACES_DIR, f"{name}.jpg")
    cv2.imwrite(save_path, face_img)
    print(f"Face registered as {name}")

    # Reload known faces and update CSV
    known_encodings, known_names = load_known_faces()
    initialize_attendance()  # Add new user to attendance with Absent
    return name

# -------------------------------
# Start camera
# -------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Could not open camera")
    exit()

print("Camera Started... Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    rgb_small = np.ascontiguousarray(rgb_small)

    try:
        locations = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(rgb_small, locations)
    except Exception as e:
        print("Face detection error:", e)
        continue

    for enc, loc in zip(encodings, locations):
        matches = face_recognition.compare_faces(known_encodings, enc)
        face_distances = face_recognition.face_distance(known_encodings, enc)

        name = "Unknown"

        if len(face_distances) > 0:
            best_match = np.argmin(face_distances)
            if matches[best_match]:
                name = known_names[best_match]

        # Handle new face
        if name == "Unknown":
            top, right, bottom, left = [v * 4 for v in loc]
            face_crop = frame[top:bottom, left:right]
            name = register_face(face_crop)

        # Mark attendance
        mark_attendance(name)

        # Draw rectangle and label
        top, right, bottom, left = [v * 4 for v in loc]
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
