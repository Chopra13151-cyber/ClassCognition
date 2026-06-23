"""
Class Cognition — AI-Powered Facial Recognition Attendance System
Built for university/college deployment.

Stack: Flask · OpenCV LBPH · SQLite (MySQL-ready) · openpyxl
Author: University Serving Project
"""

import os, json, base64, datetime, io, pickle, logging
import numpy as np
import cv2
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
import sqlite3
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = os.path.join(BASE_DIR, "class_cognition.db")
FACE_DIR    = os.path.join(BASE_DIR, "face_data")
MODEL_PATH  = os.path.join(BASE_DIR, "models", "lbph_model.yml")
LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.pkl")
EXPORTS_DIR = os.path.join(BASE_DIR, "attendance_exports")

for d in [FACE_DIR, os.path.join(BASE_DIR, "models"), EXPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Database ──────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS students (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                enrollment_no TEXT    UNIQUE NOT NULL,
                name          TEXT    NOT NULL,
                branch        TEXT    DEFAULT '',
                semester      TEXT    DEFAULT '',
                section       TEXT    DEFAULT '',
                subject       TEXT    DEFAULT '',
                face_label    INTEGER UNIQUE,
                photo_path    TEXT,
                registered_at TEXT    DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id    INTEGER NOT NULL REFERENCES students(id),
                enrollment_no TEXT    NOT NULL,
                name          TEXT    NOT NULL,
                branch        TEXT    DEFAULT '',
                semester      TEXT    DEFAULT '',
                section       TEXT    DEFAULT '',
                subject       TEXT    DEFAULT '',
                date          TEXT    NOT NULL,
                time          TEXT    NOT NULL,
                status        TEXT    DEFAULT 'Present',
                confidence    REAL,
                UNIQUE(student_id, date)
            );

            CREATE TABLE IF NOT EXISTS settings (
                key   TEXT PRIMARY KEY,
                value TEXT
            );
        """)
        # Default settings
        conn.execute("INSERT OR IGNORE INTO settings VALUES ('university_name','Your University')")
        conn.execute("INSERT OR IGNORE INTO settings VALUES ('department','Department of Computer Science')")
        conn.execute("INSERT OR IGNORE INTO settings VALUES ('session','2024-25')")
        conn.execute("INSERT OR IGNORE INTO settings VALUES ('confidence_threshold','68')")
    logger.info("Database initialized.")

init_db()

# ─── Face Recognition ──────────────────────────────────────────────────────

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

def get_threshold():
    with get_db() as conn:
        r = conn.execute("SELECT value FROM settings WHERE key='confidence_threshold'").fetchone()
    return float(r[0]) if r else 68.0

def load_recognizer():
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.read(MODEL_PATH)
        with open(LABELS_PATH, "rb") as f:
            label_map = pickle.load(f)
        return rec, label_map
    return None, {}

def decode_image(b64_string: str):
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def preprocess_face(gray_img, x, y, w, h):
    face_roi = gray_img[y:y+h, x:x+w]
    face_roi = cv2.resize(face_roi, (200, 200))
    face_roi = cv2.equalizeHist(face_roi)
    return face_roi

def detect_faces(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    return gray, faces

def train_model():
    faces, labels, label_map = [], [], {}
    with get_db() as conn:
        students = conn.execute(
            "SELECT id, face_label, enrollment_no FROM students WHERE face_label IS NOT NULL"
        ).fetchall()

    if not students:
        return False, "No students with face data found."

    for s in students:
        label   = s["face_label"]
        enr     = s["enrollment_no"]
        img_dir = os.path.join(FACE_DIR, enr)
        label_map[label] = s["id"]
        if not os.path.isdir(img_dir):
            continue
        for fname in os.listdir(img_dir):
            if not fname.lower().endswith((".jpg", ".png")):
                continue
            img = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (200, 200))
            img = cv2.equalizeHist(img)
            faces.append(img)
            labels.append(label)

    if not faces:
        return False, "No face images found on disk."

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=100.0
    )
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH)
    with open(LABELS_PATH, "wb") as f:
        pickle.dump(label_map, f)
    logger.info(f"Model trained: {len(faces)} samples, {len(students)} students.")
    return True, f"Trained on {len(faces)} samples from {len(students)} students."

# ─── Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

# ── Settings ──

@app.route("/api/settings", methods=["GET"])
def get_settings():
    with get_db() as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    return jsonify({r["key"]: r["value"] for r in rows})

@app.route("/api/settings", methods=["POST"])
def save_settings():
    data = request.json or {}
    with get_db() as conn:
        for k, v in data.items():
            conn.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (k, str(v)))
    return jsonify({"success": True})

# ── Students ──

@app.route("/api/register", methods=["POST"])
def register_student():
    data = request.json or {}
    name          = data.get("name", "").strip()
    enrollment_no = data.get("enrollment_no", "").strip().upper()
    branch        = data.get("branch", "").strip()
    semester      = data.get("semester", "").strip()
    section       = data.get("section", "").strip()
    subject       = data.get("subject", "").strip()
    images_b64    = data.get("images", [])

    if not name or not enrollment_no:
        return jsonify({"success": False, "message": "Name and Enrollment No. are required."}), 400
    if len(images_b64) < 5:
        return jsonify({"success": False, "message": "Please capture at least 5 face samples."}), 400

    with get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM students WHERE enrollment_no=?", (enrollment_no,)
        ).fetchone()
        if existing:
            return jsonify({"success": False, "message": f"Enrollment No. {enrollment_no} already registered."}), 409
        max_label = conn.execute("SELECT MAX(face_label) FROM students").fetchone()[0]
        face_label = (max_label or 0) + 1

    img_dir = os.path.join(FACE_DIR, enrollment_no)
    os.makedirs(img_dir, exist_ok=True)
    saved = 0
    first_photo = None

    for i, b64 in enumerate(images_b64):
        bgr = decode_image(b64)
        if bgr is None:
            continue
        gray, faces = detect_faces(bgr)
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda r: r[2]*r[3])
        face_roi = preprocess_face(gray, x, y, w, h)
        path = os.path.join(img_dir, f"face_{i:03d}.jpg")
        cv2.imwrite(path, face_roi)
        if first_photo is None:
            first_photo = path
        saved += 1

    if saved < 3:
        import shutil; shutil.rmtree(img_dir, ignore_errors=True)
        return jsonify({"success": False,
            "message": f"Only detected faces in {saved} frames. Improve lighting and try again."}), 400

    with get_db() as conn:
        conn.execute(
            "INSERT INTO students (enrollment_no,name,branch,semester,section,subject,face_label,photo_path) VALUES (?,?,?,?,?,?,?,?)",
            (enrollment_no, name, branch, semester, section, subject, face_label, first_photo)
        )

    ok, msg = train_model()
    return jsonify({"success": True,
        "message": f"{name} registered with {saved} samples. {msg}"})

@app.route("/api/students", methods=["GET"])
def get_students():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id,enrollment_no,name,branch,semester,section,subject,registered_at FROM students ORDER BY name"
        ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/students/<int:sid>", methods=["DELETE"])
def delete_student(sid):
    with get_db() as conn:
        s = conn.execute("SELECT enrollment_no,name FROM students WHERE id=?", (sid,)).fetchone()
        if not s:
            return jsonify({"success": False, "message": "Student not found"}), 404
        conn.execute("DELETE FROM attendance WHERE student_id=?", (sid,))
        conn.execute("DELETE FROM students WHERE id=?", (sid,))
    import shutil
    shutil.rmtree(os.path.join(FACE_DIR, s["enrollment_no"]), ignore_errors=True)
    train_model()
    return jsonify({"success": True, "message": f"{s['name']} removed successfully."})

# ── Recognition ──

@app.route("/api/recognize", methods=["POST"])
def recognize():
    data = request.json or {}
    bgr  = decode_image(data.get("image", ""))
    if bgr is None:
        return jsonify({"matched": False, "message": "Invalid image"}), 400

    gray, faces = detect_faces(bgr)

    if len(faces) == 0:
        return jsonify({"matched": False, "face_detected": False, "message": "No face detected"})

    x, y, w, h = max(faces, key=lambda r: r[2]*r[3])
    face_roi = preprocess_face(gray, x, y, w, h)

    recognizer, label_map = load_recognizer()
    if recognizer is None:
        return jsonify({"matched": False, "face_detected": True,
                        "message": "No trained model yet. Register students first.",
                        "bbox": [int(x),int(y),int(w),int(h)]})

    label, confidence = recognizer.predict(face_roi)
    threshold = get_threshold()
    logger.info(f"Predict → label={label}, confidence={confidence:.2f}, threshold={threshold}")

    if confidence > threshold:
        return jsonify({
            "matched": False, "face_detected": True,
            "message": "Face not recognized",
            "confidence": round(float(confidence), 2),
            "bbox": [int(x),int(y),int(w),int(h)]
        })

    student_id = label_map.get(label)
    if not student_id:
        return jsonify({"matched": False, "face_detected": True, "message": "Label error"})

    with get_db() as conn:
        student = conn.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
        if not student:
            return jsonify({"matched": False, "face_detected": True, "message": "Record missing"})

        now   = datetime.datetime.now()
        date  = now.strftime("%Y-%m-%d")
        time_ = now.strftime("%H:%M:%S")

        already = conn.execute(
            "SELECT id FROM attendance WHERE student_id=? AND date=?", (student_id, date)
        ).fetchone()

        if not already:
            conn.execute(
                """INSERT INTO attendance
                   (student_id,enrollment_no,name,branch,semester,section,subject,date,time,confidence)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (student_id, student["enrollment_no"], student["name"],
                 student["branch"], student["semester"], student["section"],
                 student["subject"], date, time_, round(float(confidence), 2))
            )

    return jsonify({
        "matched": True, "face_detected": True,
        "already_marked": already is not None,
        "message": "Already marked today" if already else "Attendance marked!",
        "student": {
            "name":          student["name"],
            "enrollment_no": student["enrollment_no"],
            "branch":        student["branch"],
            "semester":      student["semester"],
            "section":       student["section"],
            "subject":       student["subject"],
        },
        "confidence": round(float(confidence), 2),
        "match_percent": round(max(0, (1 - confidence/100)*100), 1),
        "time": time_,
        "bbox": [int(x),int(y),int(w),int(h)]
    })

# ── Attendance ──

@app.route("/api/attendance", methods=["GET"])
def get_attendance():
    date    = request.args.get("date", datetime.date.today().isoformat())
    section = request.args.get("section", "")
    subject = request.args.get("subject", "")

    query  = "SELECT * FROM attendance WHERE date=?"
    params = [date]
    if section: query += " AND section=?"; params.append(section)
    if subject: query += " AND subject=?"; params.append(subject)
    query += " ORDER BY time"

    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/attendance/stats", methods=["GET"])
def attendance_stats():
    today = datetime.date.today().isoformat()
    with get_db() as conn:
        total   = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        present = conn.execute(
            "SELECT COUNT(DISTINCT student_id) FROM attendance WHERE date=?", (today,)
        ).fetchone()[0]
        # Weekly data for chart
        week = []
        for i in range(6, -1, -1):
            d = (datetime.date.today() - datetime.timedelta(days=i)).isoformat()
            cnt = conn.execute(
                "SELECT COUNT(DISTINCT student_id) FROM attendance WHERE date=?", (d,)
            ).fetchone()[0]
            week.append({"date": d, "present": cnt})
    return jsonify({
        "total_students": total,
        "present_today":  present,
        "absent_today":   max(0, total - present),
        "attendance_pct": round((present/total*100) if total else 0, 1),
        "weekly": week
    })

@app.route("/api/attendance/export", methods=["GET"])
def export_attendance():
    date    = request.args.get("date", datetime.date.today().isoformat())
    section = request.args.get("section", "")
    subject = request.args.get("subject", "")

    query  = "SELECT * FROM attendance WHERE date=?"
    params = [date]
    if section: query += " AND section=?"; params.append(section)
    if subject: query += " AND subject=?"; params.append(subject)
    query += " ORDER BY enrollment_no"

    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()
        cfg  = {r["key"]: r["value"] for r in conn.execute("SELECT key,value FROM settings").fetchall()}

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"Attendance {date}"

    # Color palette
    navy     = PatternFill("solid", fgColor="0D1B2A")
    dark     = PatternFill("solid", fgColor="112233")
    alt      = PatternFill("solid", fgColor="0A1520")
    gold_f   = Font(bold=True, color="FFD700", size=12)
    white_f  = Font(color="FFFFFF", size=11)
    muted_f  = Font(color="AAAACC", size=10)
    center   = Alignment(horizontal="center", vertical="center")
    bs       = Side(style="thin", color="223355")
    border   = Border(left=bs, right=bs, top=bs, bottom=bs)

    # University header
    ws.merge_cells("A1:J1")
    ws["A1"] = cfg.get("university_name", "University")
    ws["A1"].font      = Font(bold=True, color="FFD700", size=16)
    ws["A1"].fill      = PatternFill("solid", fgColor="050D18")
    ws["A1"].alignment = center

    ws.merge_cells("A2:J2")
    ws["A2"] = cfg.get("department", "Department")
    ws["A2"].font = Font(color="AAAACC", size=12)
    ws["A2"].fill = PatternFill("solid", fgColor="050D18")
    ws["A2"].alignment = center

    ws.merge_cells("A3:J3")
    ws["A3"] = f"Class Cognition — Attendance Report  |  Date: {date}  |  Session: {cfg.get('session','')}"
    ws["A3"].font = Font(bold=True, color="4FC3F7", size=11)
    ws["A3"].fill = PatternFill("solid", fgColor="080F1A")
    ws["A3"].alignment = center

    # Sub-info
    ws.merge_cells("A4:E4")
    ws["A4"] = f"Section: {section or 'All'}    Subject: {subject or 'All'}"
    ws["A4"].font = muted_f; ws["A4"].fill = navy; ws["A4"].alignment = center

    ws.merge_cells("F4:J4")
    ws["F4"] = f"Total Present: {len(rows)}"
    ws["F4"].font = Font(bold=True, color="00FF88", size=11)
    ws["F4"].fill = navy; ws["F4"].alignment = center

    headers = ["#","Enrollment No.","Student Name","Branch","Semester","Section","Subject","Date","Time In","Status"]
    for col, h in enumerate(headers, 1):
        c = ws.cell(row=5, column=col, value=h)
        c.font = gold_f; c.fill = dark; c.alignment = center; c.border = border

    for i, row in enumerate(rows, 1):
        fill = navy if i%2==0 else alt
        vals = [i, row["enrollment_no"], row["name"], row["branch"] or "—",
                row["semester"] or "—", row["section"] or "—",
                row["subject"] or "—", row["date"], row["time"], row["status"]]
        for col, val in enumerate(vals, 1):
            c = ws.cell(row=5+i, column=col, value=val)
            c.font = white_f if col in (3,) else muted_f
            c.fill = fill; c.alignment = center; c.border = border

    widths = [5,18,24,12,12,12,18,14,12,12]
    for col, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64+col)].width = w
    for r in range(1,5): ws.row_dimensions[r].height = 24
    ws.row_dimensions[5].height = 20

    fname = f"ClassCognition_Attendance_{date}.xlsx"
    path  = os.path.join(EXPORTS_DIR, fname)
    wb.save(path)
    return send_file(path, as_attachment=True, download_name=fname)

# ── Utilities ──

@app.route("/api/retrain", methods=["POST"])
def retrain():
    ok, msg = train_model()
    return jsonify({"success": ok, "message": msg})

@app.route("/api/health", methods=["GET"])
def health():
    rec, lm = load_recognizer()
    with get_db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    return jsonify({
        "status": "ok",
        "model_loaded": rec is not None,
        "students_trained": len(lm),
        "total_students": total,
        "threshold": get_threshold()
    })

if __name__ == "__main__":
    print("\n" + "="*52)
    print("  ██████╗██╗      █████╗ ███████╗███████╗")
    print("  Class Cognition — AI Attendance System")
    print("  Running at: http://localhost:5050")
    print("="*52 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5050)

# ── Date-range export ──────────────────────────────────────────────────────

@app.route("/api/attendance/export/range", methods=["GET"])
def export_range():
    """Export attendance for a date range as a single Excel with per-day sheets."""
    date_from = request.args.get("from", datetime.date.today().isoformat())
    date_to   = request.args.get("to",   datetime.date.today().isoformat())
    section   = request.args.get("section", "")

    with get_db() as conn:
        cfg     = {r["key"]: r["value"] for r in conn.execute("SELECT key,value FROM settings").fetchall()}
        students = conn.execute("SELECT * FROM students ORDER BY enrollment_no").fetchall()

        query = "SELECT * FROM attendance WHERE date BETWEEN ? AND ?"
        params = [date_from, date_to]
        if section:
            query += " AND section=?"; params.append(section)
        query += " ORDER BY date, enrollment_no"
        all_rows = conn.execute(query, params).fetchall()

    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # remove default sheet

    # Group by date
    from collections import defaultdict
    by_date = defaultdict(list)
    for row in all_rows:
        by_date[row["date"]].append(row)

    navy    = PatternFill("solid", fgColor="0D1B2A")
    dark    = PatternFill("solid", fgColor="112233")
    alt     = PatternFill("solid", fgColor="0A1520")
    gold_f  = Font(bold=True, color="FFD700", size=11)
    white_f = Font(color="FFFFFF", size=10)
    muted_f = Font(color="AAAACC", size=10)
    center  = Alignment(horizontal="center", vertical="center")
    bs      = Side(style="thin", color="223355")
    border  = Border(left=bs, right=bs, top=bs, bottom=bs)

    # Summary sheet
    ws_sum = wb.create_sheet("Summary")
    ws_sum["A1"] = f"Class Cognition — Attendance Summary"
    ws_sum["A1"].font = Font(bold=True, color="FFD700", size=14)
    ws_sum["A1"].fill = PatternFill("solid", fgColor="050D18")
    ws_sum["A1"].alignment = center
    ws_sum.merge_cells("A1:E1")

    ws_sum["A2"] = f"{cfg.get('university_name','')}  |  {cfg.get('department','')}  |  Period: {date_from} to {date_to}"
    ws_sum["A2"].font = Font(color="4FC3F7", size=10)
    ws_sum["A2"].fill = PatternFill("solid", fgColor="080F1A")
    ws_sum["A2"].alignment = center
    ws_sum.merge_cells("A2:E2")

    hdrs = ["Date", "Total Present", "Total Students", "Attendance %", "Section"]
    for col, h in enumerate(hdrs, 1):
        c = ws_sum.cell(row=3, column=col, value=h)
        c.font=gold_f; c.fill=dark; c.alignment=center; c.border=border

    for i, (date, rows) in enumerate(sorted(by_date.items()), 1):
        pct = round(len(rows)/len(students)*100, 1) if students else 0
        vals = [date, len(rows), len(students), f"{pct}%", section or "All"]
        fill = navy if i%2==0 else alt
        for col, val in enumerate(vals, 1):
            c = ws_sum.cell(row=3+i, column=col, value=val)
            c.font=muted_f; c.fill=fill; c.alignment=center; c.border=border

    for col, w in enumerate([14,14,14,14,10], 1):
        ws_sum.column_dimensions[chr(64+col)].width = w
    ws_sum.row_dimensions[1].height = 28
    ws_sum.row_dimensions[3].height = 18

    # Per-day sheets
    for date, rows in sorted(by_date.items()):
        ws = wb.create_sheet(date)
        ws.merge_cells("A1:H1")
        ws["A1"] = f"Attendance — {date}  |  {cfg.get('university_name','')}"
        ws["A1"].font = Font(bold=True, color="FFD700", size=12)
        ws["A1"].fill = PatternFill("solid", fgColor="050D18")
        ws["A1"].alignment = center

        hdrs2 = ["#","Enrollment No.","Name","Branch","Semester","Section","Time In","Status"]
        for col, h in enumerate(hdrs2, 1):
            c = ws.cell(row=2, column=col, value=h)
            c.font=gold_f; c.fill=dark; c.alignment=center; c.border=border

        for i, row in enumerate(rows, 1):
            fill = navy if i%2==0 else alt
            vals = [i, row["enrollment_no"], row["name"], row["branch"] or "—",
                    row["semester"] or "—", row["section"] or "—", row["time"], row["status"]]
            for col, val in enumerate(vals, 1):
                c = ws.cell(row=2+i, column=col, value=val)
                c.font = white_f if col==3 else muted_f
                c.fill=fill; c.alignment=center; c.border=border

        for col, w in enumerate([5,18,22,12,12,10,12,12], 1):
            ws.column_dimensions[chr(64+col)].width = w

    fname = f"ClassCognition_Range_{date_from}_to_{date_to}.xlsx"
    path  = os.path.join(EXPORTS_DIR, fname)
    wb.save(path)
    return send_file(path, as_attachment=True, download_name=fname)
