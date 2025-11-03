import cv2
import mediapipe as mp
import os
import time

dedo_colores = {
    0: (0, 0, 255),
    1: (0, 255, 0),
    2: (255, 0, 0),
    3: (0, 255, 255),
    4: (0, 165, 255)
}

dedo_puntas = [4, 8, 12, 16, 20]

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cam = cv2.VideoCapture(0)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:

    while cam.isOpened():
        ret, frame = cam.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                dedos_levantados = []
                dedos_cerrados = []
                for i, tip_idx in enumerate(dedo_puntas):
                    if i == 0:
                        base_pulgar = hand_landmarks.landmark[2].x
                        punta_pulgar = hand_landmarks.landmark[tip_idx].x
                        if punta_pulgar < base_pulgar:
                            dedos_levantados.append(i)
                        else:
                            dedos_cerrados.append(i)
                    else:
                        if hand_landmarks.landmark[tip_idx].y < hand_landmarks.landmark[tip_idx - 2].y:
                            dedos_levantados.append(i)
                        else:
                            dedos_cerrados.append(i)

                if len(dedos_levantados) == 1 and len(dedos_cerrados) == 4:
                    dedo = dedos_levantados[0]
                    if dedo == 2:
                        cv2.putText(frame, "Apagando PC...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                        cv2.imshow("Hand Tracking", frame)
                        cv2.waitKey(1000)
                        os.system("shutdown /s /t 1")
                        cam.release()
                        cv2.destroyAllWindows()
                        exit()
                    else:
                        h, w, _ = frame.shape
                        cx = int(hand_landmarks.landmark[dedo_puntas[dedo]].x * w)
                        cy = int(hand_landmarks.landmark[dedo_puntas[dedo]].y * h)
                        cv2.circle(frame, (cx, cy), 15, dedo_colores[dedo], -1)

        cv2.imshow("Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cam.release()
cv2.destroyAllWindows()