import time
import cv2
import requests

API_URL = "http://127.0.0.1:8000/api/recognize/"
SCAN_INTERVAL_SEC = 2.5


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open OpenCV VideoCapture(0).")
        return

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    last_sent = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (56, 189, 248), 2)

            now = time.monotonic()
            if len(faces) > 0 and (now - last_sent) >= SCAN_INTERVAL_SEC:
                last_sent = now
                encoded_ok, jpg = cv2.imencode(".jpg", frame)
                if encoded_ok:
                    resp = requests.post(
                        API_URL,
                        files={"face_image": ("frame.jpg", jpg.tobytes(), "image/jpeg")},
                        data={"source": "OpenCV Live Camera"},
                        timeout=15,
                    )
                    print(resp.status_code, resp.json())

            cv2.imshow("OpenCV Attendance Camera (Press Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()