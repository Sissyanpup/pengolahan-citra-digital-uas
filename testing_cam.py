# testing_cam.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model


def run_camera(model_path):
    model = load_model(model_path)
    print("[INFO] Camera model loaded")

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ROI tempat menulis
        x, y, w, h = 100, 100, 200, 200
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        roi = frame[y:y+h, x:x+w]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)

        # Preprocessing untuk MNIST
        img = cv2.resize(gray, (28, 28))
        img = img / 255.0
        img = img.reshape(1, 28, 28, 1)

        pred = model.predict(img, verbose=0)
        digit = np.argmax(pred)

        cv2.putText(frame, f"Digit: {digit}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Digit Recognition MNIST", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
