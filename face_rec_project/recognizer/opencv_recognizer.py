import cv2
import numpy as np

from .models import FaceProfile

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_SIZE = (200, 200)
# Lower LBPH distance means closer match; adjust based on printed distance values
MAX_LBPH_DISTANCE = 95.0


def _load_face_detector():
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    if detector.empty():
        raise RuntimeError("Failed to load OpenCV Haar cascade face detector.")
    return detector


def _extract_grayscale_face(image_bytes, detector):
    np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=(80, 80),
    )
    if len(faces) == 0:
        return None

    # Use the largest detected face region
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    roi = gray[y : y + h, x : x + w]
    return cv2.resize(roi, FACE_SIZE)


def _train_lbph_from_profiles(detector):
    faces = []
    labels = []
    label_to_profile = {}

    for profile in FaceProfile.objects.filter(is_active=True).exclude(face_image=""):
        if not profile.face_image:
            continue
        try:
            with profile.face_image.open("rb") as f:
                face_roi = _extract_grayscale_face(f.read(), detector)
        except OSError:
            continue

        if face_roi is not None:
            faces.append(face_roi)
            labels.append(profile.pk)
            label_to_profile[profile.pk] = profile

    if not faces:
        return None, {}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels, dtype=np.int32))
    return recognizer, label_to_profile


def recognize_face_from_bytes(image_bytes):
    """
    Detects a face in `image_bytes` and matches it against enrolled FaceProfile images.
    Returns `(profile, confidence_percent, error_message)`.
    """
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        return None, None, "Install opencv-contrib-python so cv2.face LBPH is available."

    detector = _load_face_detector()
    query_face = _extract_grayscale_face(image_bytes, detector)
    if query_face is None:
        return None, None, "No face detected by OpenCV. Attendance not marked."

    recognizer, label_to_profile = _train_lbph_from_profiles(detector)
    if recognizer is None or not label_to_profile:
        return None, None, "No enrolled face photos with detectable faces found. Attendance not marked."

    pred_id, distance = recognizer.predict(query_face)
    print(f"[OpenCV LBPH] pred_id={pred_id}, distance={distance:.2f}, threshold={MAX_LBPH_DISTANCE}")

    if pred_id not in label_to_profile or distance > MAX_LBPH_DISTANCE:
        return (
            None,
            None,
            f"Face not recognized (LBPH distance {distance:.1f} > {MAX_LBPH_DISTANCE}). Attendance not marked.",
        )

    confidence = max(0.0, min(100.0, (1.0 - (distance / MAX_LBPH_DISTANCE)) * 100.0))
    return label_to_profile[pred_id], round(confidence, 2), None