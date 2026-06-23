# 🎓 Class Cognition
### AI-Powered Facial Recognition Attendance System

A university serving project — automatically marks student attendance by scanning faces in real time.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
python run.py

# 3. Open browser
http://localhost:5050
```

---

## 🗂 Project Structure

```
class_cognition/
├── app.py                  # Flask backend + AI recognition engine
├── run.py                  # Startup script
├── requirements.txt        # Python dependencies
├── class_cognition.db      # SQLite database (auto-created)
├── face_data/              # Stored face images per student
│   └── 2021CS001/
│       ├── face_000.jpg
│       └── face_001.jpg
├── models/
│   ├── lbph_model.yml      # Trained OpenCV LBPH model
│   └── labels.pkl          # Label → student ID map
├── attendance_exports/     # Downloaded Excel reports
└── templates/
    └── index.html          # Frontend (single-page app)
```

---

## ⚙️ How It Works

| Step | Action |
|------|--------|
| 1 | Register student → capture 5–10 face photos |
| 2 | System trains OpenCV LBPH model automatically |
| 3 | On scan tab → start camera → faces matched in real-time |
| 4 | Green overlay = recognized + attendance marked in DB |
| 5 | Red overlay = face not recognized |
| 6 | Export attendance to Excel any time |

---

## 🔧 Tech Stack

- **Backend:** Python 3.10+, Flask, Flask-CORS  
- **AI / CV:** OpenCV 4.x, LBPH Face Recognizer, Haar Cascade  
- **Database:** SQLite (easily swappable to MySQL — change `DB_PATH` and use `mysql-connector-python`)  
- **Frontend:** Vanilla HTML/CSS/JS, single-page app, no frameworks  
- **Export:** openpyxl (styled Excel reports)

---

## 🔄 Switch to MySQL

In `app.py`, replace the `get_db()` function with:

```python
import mysql.connector
def get_db():
    return mysql.connector.connect(
        host="localhost", user="root",
        password="your_password", database="class_cognition"
    )
```

---

## 📦 Settings

Adjust in the Settings tab:
- University / Department name (shown in Excel exports)
- Confidence threshold (default 68 — lower = stricter matching)

---

*Built as a University Serving Project*  
*Stack: Python · Flask · OpenCV · SQLite · HTML/CSS/JS*
