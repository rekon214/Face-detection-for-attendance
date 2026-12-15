import sqlite3
from datetime import datetime

DB_NAME = "attendance.db"
def create_database():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            UNIQUE(name, date)
        )
    """)

    conn.commit()
    conn.close()

def mark_attendance(name):

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    now = datetime.now()

    date = now.strftime("5Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    try:


        cursor.execute("""
            INSERT INTO attendance (name, date, time)
            VALUES (?, ?, ?)
        """, (name, date, time))

        conn.commit()

        print(f"Attendance marked: {name} at {time}")

        result = True

    except sqlite3.IntegrityError:

        print(f"{name} has alreasy marked attendance today.")

        result = False

    conn.close()

    return result

def view_attendance():

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT name, date, time
        FROM attendance
        ORDER BY date DESC, time DESC
    """)

    recordws = cursor.fetchall()

    print("\n------ATTENDANCE RECORDS------")

    for record in records:
        print(
            f"Name: {record[0]} | "
            f"Date: {record[1]} | "
            F"Time: {record[2]}"
        )

    conn.close()

if __name__ == "__main__":

    create_database()

    print("1. mark attendance")
    print("2. View attendance")

    choice = input("Enetr choice: ")

    if choice -- "1":
        name == input("Enter name: ")
        mark_attendance(name)

    elif choice =="2":
        view_attendance()