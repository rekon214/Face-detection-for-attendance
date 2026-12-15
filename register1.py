import cv2
import numpy as np
import os

# Model paths
YUNET = "YUNET.onnx"
SFACE = "SFACE.onnx"

# Load models
detector = cv2.FaceDetectorYN.create(
    YUNET,
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)

recognizer = cv2.FaceRecognizerSF.create(
    SFACE,
    ""
)

# Enter person's name
name = input("Enter person's name: ")

features = []
labels = []

# Load existing registered faces
if os.path.exists("faces.npz"):
    data = np.load("faces.npz", allow_pickle=False)
    features = list(data["features"])
    labels = list(data["labels"])

# Open webcam
cap = cv2.VideoCapture(0)

print("Press S to save a face sample")
print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot access webcam")
        break

    detector.setInputSize((frame.shape[1], frame.shape[0]))

    _, faces = detector.detect(frame)

    if faces is not None:

        for face in faces:

            x, y, w, h = face[:4].astype(int)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    cv2.putText(
        frame,
        f"Samples: {sum(label == name for label in labels)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Face Registration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):

        if faces is not None and len(faces) > 0:

            face = faces[0]

            aligned_face = recognizer.alignCrop(
                frame,
                face
            )

            feature = recognizer.feature(aligned_face)

            features.append(feature.flatten())
            labels.append(name)

            print(f"Face sample saved for {name}")

        else:
            print("No face detected!")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save registered faces
np.savez(
    "faces.npz",
    features=np.array(features, dtype=np.float32),
    labels=np.array(labels)
)

print("Registration completed!")