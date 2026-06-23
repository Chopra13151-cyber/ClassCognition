"""
Class Cognition — MySQL Migration Helper
========================================
Run this ONCE if you want to switch from SQLite → MySQL.

Steps:
  1. pip install mysql-connector-python
  2. Create the MySQL database: CREATE DATABASE class_cognition;
  3. Edit MYSQL_CONFIG below
  4. python mysql_migrate.py

After migration, update app.py: replace get_db() with the MySQL version shown at bottom.
"""

import sqlite3, json, sys, os

MYSQL_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "your_password",   # ← change this
    "database": "class_cognition",
}

SQLITE_PATH = os.path.join(os.path.dirname(__file__), "class_cognition.db")

MYSQL_SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    enrollment_no VARCHAR(50)  UNIQUE NOT NULL,
    name          VARCHAR(100) NOT NULL,
    branch        VARCHAR(50)  DEFAULT '',
    semester      VARCHAR(20)  DEFAULT '',
    section       VARCHAR(10)  DEFAULT '',
    subject       VARCHAR(100) DEFAULT '',
    face_label    INT          UNIQUE,
    photo_path    TEXT,
    registered_at DATETIME     DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS attendance (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    student_id    INT          NOT NULL,
    enrollment_no VARCHAR(50)  NOT NULL,
    name          VARCHAR(100) NOT NULL,
    branch        VARCHAR(50)  DEFAULT '',
    semester      VARCHAR(20)  DEFAULT '',
    section       VARCHAR(10)  DEFAULT '',
    subject       VARCHAR(100) DEFAULT '',
    date          DATE         NOT NULL,
    time          TIME         NOT NULL,
    status        VARCHAR(20)  DEFAULT 'Present',
    confidence    FLOAT,
    UNIQUE KEY uq_student_date (student_id, date)
);

CREATE TABLE IF NOT EXISTS settings (
    `key`   VARCHAR(100) PRIMARY KEY,
    `value` TEXT
);
"""

def migrate():
    try:
        import mysql.connector
    except ImportError:
        print("[ERROR] Run: pip install mysql-connector-python")
        sys.exit(1)

    print("Connecting to MySQL…")
    conn_m = mysql.connector.connect(**MYSQL_CONFIG)
    cur    = conn_m.cursor()

    print("Creating tables…")
    for stmt in MYSQL_SCHEMA.strip().split(";"):
        s = stmt.strip()
        if s:
            cur.execute(s)
    conn_m.commit()

    print("Reading SQLite data…")
    conn_s = sqlite3.connect(SQLITE_PATH)
    conn_s.row_factory = sqlite3.Row

    for table in ("students", "attendance", "settings"):
        rows = conn_s.execute(f"SELECT * FROM {table}").fetchall()
        print(f"  {table}: {len(rows)} rows")
        for row in rows:
            cols = list(row.keys())
            vals = list(row)
            placeholders = ",".join(["%s"]*len(cols))
            sql = f"INSERT IGNORE INTO {table} ({','.join(cols)}) VALUES ({placeholders})"
            cur.execute(sql, vals)
    conn_m.commit()
    conn_s.close()
    conn_m.close()
    print("\n✅ Migration complete!")
    print("\nNow update app.py — replace get_db() with:")
    print("""
import mysql.connector
def get_db():
    conn = mysql.connector.connect(
        host='localhost', user='root',
        password='your_password', database='class_cognition'
    )
    conn.row_factory = None  # remove this line for MySQL
    return conn
""")

if __name__ == "__main__":
    migrate()
