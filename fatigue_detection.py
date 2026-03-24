import cv2
import dlib
import numpy as np
import winsound
from math import hypot

# --------------------------------------------------
# Fonctions utilitaires
# --------------------------------------------------
def euclidean_distance(p1, p2):
    return hypot(p2[0] - p1[0], p2[1] - p1[1])

def shape_to_np(shape):
    coords = np.zeros((68, 2), dtype="int")
    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

def eye_aspect_ratio(eye):
    A = euclidean_distance(eye[1], eye[5])
    B = euclidean_distance(eye[2], eye[4])
    C = euclidean_distance(eye[0], eye[3])

    if C == 0:
        return 0.0

    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = euclidean_distance(mouth[2], mouth[10])  # 50 - 58
    B = euclidean_distance(mouth[4], mouth[8])   # 52 - 56
    C = euclidean_distance(mouth[0], mouth[6])   # 48 - 54

    if C == 0:
        return 0.0

    return (A + B) / (2.0 * C)

# --------------------------------------------------
# Paramètres
# --------------------------------------------------
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

LEFT_EYE_IDX = list(range(42, 48))
RIGHT_EYE_IDX = list(range(36, 42))
MOUTH_IDX = list(range(48, 60))

EAR_THRESHOLD = 0.23
MAR_THRESHOLD = 0.60

DROWSY_FRAMES_THRESHOLD = 15
YAWN_FRAMES_THRESHOLD = 10

closed_eyes_frames = 0
yawn_frames = 0

# pour éviter que l’alarme sonne à chaque frame
alarm_on = False

# --------------------------------------------------
# Initialisation dlib
# --------------------------------------------------
detector = dlib.get_frontal_face_detector()

try:
    predictor = dlib.shape_predictor(PREDICTOR_PATH)
except RuntimeError:
    print("Erreur : impossible de charger shape_predictor_68_face_landmarks.dat")
    print("Place ce fichier dans le meme dossier que ce script.")
    exit()

# --------------------------------------------------
# Webcam
# --------------------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la camera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erreur : impossible de lire l'image de la camera.")
        break

    frame = cv2.resize(frame, (900, 650))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    status_text = "NO FACE"
    status_color = (0, 165, 255)
    avg_ear = 0.0
    mar = 0.0

    faces = detector(gray)

    if len(faces) > 0:
        face = max(faces, key=lambda rect: rect.width() * rect.height())

        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        shape = predictor(gray, face)
        shape = shape_to_np(shape)

        left_eye = shape[LEFT_EYE_IDX]
        right_eye = shape[RIGHT_EYE_IDX]
        mouth = shape[MOUTH_IDX]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        mar = mouth_aspect_ratio(mouth)

        for (x, y) in np.concatenate((left_eye, right_eye), axis=0):
            cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)

        for (x, y) in mouth:
            cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)

        cv2.polylines(frame, [left_eye], True, (0, 255, 0), 1)
        cv2.polylines(frame, [right_eye], True, (0, 255, 0), 1)
        cv2.polylines(frame, [mouth], True, (255, 0, 255), 1)

        if avg_ear < EAR_THRESHOLD:
            closed_eyes_frames += 1
        else:
            closed_eyes_frames = 0

        if mar > MAR_THRESHOLD:
            yawn_frames += 1
        else:
            yawn_frames = 0

        is_drowsy = closed_eyes_frames >= DROWSY_FRAMES_THRESHOLD
        is_yawning = yawn_frames >= YAWN_FRAMES_THRESHOLD

        if is_drowsy and is_yawning:
            status_text = "DROWSY + YAWNING"
            status_color = (0, 0, 255)

            if not alarm_on:
                winsound.Beep(4000, 400)
                winsound.Beep(4000, 400)
                alarm_on = True

        elif is_drowsy:
            status_text = "DROWSY"
            status_color = (0, 0, 255)

            if not alarm_on:
                winsound.Beep(4000, 400)
                winsound.Beep(4000, 400)
                alarm_on = True

        elif is_yawning:
            status_text = "YAWNING"
            status_color = (0, 255, 255)
            alarm_on = False

        else:
            status_text = "AWAKE"
            status_color = (0, 255, 0)
            alarm_on = False

    else:
        closed_eyes_frames = 0
        yawn_frames = 0
        alarm_on = False

    cv2.putText(
        frame,
        f"Status: {status_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        status_color,
        3
    )

    cv2.putText(
        frame,
        f"Closed Eyes Frames: {closed_eyes_frames}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Yawn Frames: {yawn_frames}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"EAR: {avg_ear:.3f}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"MAR: {mar:.3f}",
        (20, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press q to quit",
        (20, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (200, 200, 200),
        2
    )

    cv2.imshow("Driver Monitoring System - ADAS", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()