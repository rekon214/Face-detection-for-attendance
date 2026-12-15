import cv2
import numpy as np
from attendance import create_database, mark_attendance

#initialize database
create_database()

#load YuNet
detector = cv2.FaceDetectorYN.create(
    "YUNET.onnx",
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)

#load SFace
recognizer = cv2.FaceRecognizerSF.create(
    "SFACE.onnx",
    ""
)

#Load registered facial features
data = np.load("faces.npz")

known_features = data["features"].astype(np.float32)
known_labels = data["labels"]

#Normalize registered features
known_features = known_features / (
    np.linalg.norm(known_features,axis=1, keepdims=True) + 1e-10
)

THRESHOLD = 0.363

#PREVENT REPEATEED messages during webcam recognition
announced = set()

#open webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        print("webcam not available")
        break

    detector.setInputSize(
        (frame.shape[1], frame.shape[0])
    )

    _, faces = detector.detect(frame)

    if faces is not None:

       for face in faces:

           x, y, w, h = face[:4].astype(int)

           #align face
           aligned_face = recognizer.alignCrop(
              
               frame, face
           )

           #extract facial features
           feature = recognizer.feature(
               aligned_face
           ).flatten()

           #normalize feature
           feature = feature / (
               np.linalg.norm(feature) + 1e-10
           )

           #compare against registered people
           scores = np.dot(known_features, feature)

           best_index = np.argmax(scores)
           best_score = scores[best_index]

           if best_score >= THRESHOLD:

               name = str(known_labels[best_index])

               #mark attendance once per dayy
               if name not in announced:

                   marked = mark_attendance(name)

                   announced.add(name)

                   if marked:
                       status = "attendance Marked"
                   else:
                       status = "already_Marked"

               else:
                   status ="Recognized"

               color = (0, 255, 0)

           else:

               name = "unknown"
               status = "not registered"
               color = (0,0, 255)

           #display bounding box
           cv2.rectangle(
               frame,
               (x, y),
               (x+w, y+h),
               color,
               2
           )

           #display name and similiarity
           cv2.putText(
               frame,
               f"{name} ({best_score:.2f})",
               (x, y - 30),
               cv2.FONT_HERSHEY_SIMPLEX,
               0.7,
               color,
               2
           )
           cv2.putText(
               frame,
               status,
               (x, y - 8),
               cv2.FONT_HERSHEY_SIMPLEX,
               0.5,
               color,
               2
            )

    cv2.imshow("Face Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()