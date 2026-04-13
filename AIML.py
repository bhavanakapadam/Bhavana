import cv2
import numpy as np
import serial
import time
from keras.models import load_model
from gtts import gTTS
import winsound
import os

# -----------------------------
# SETUP
# -----------------------------

# Load model
model = load_model("emotion_model.h5")
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Serial connection to Pico
# Change COM3 to the correct port on your PC
pico = serial.Serial("COM3", 115200, timeout=1)
time.sleep(2)

# Webcam
cam = cv2.VideoCapture(0)

print("PC Emotion Detection Ready...")
print("Sending emotions to Pico...")

last_emotion = ""

while True:
    ret, frame = cam.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48,48))
        roi = roi.astype("float") / 255.0
        roi = np.reshape(roi, (1,48,48,1))

        prediction = model.predict(roi)
        emotion = emotion_labels[prediction.argmax()]

        # Draw box + label
        cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

        # Avoid repeated audio
        if emotion != last_emotion:
            print("Detected:", emotion)
            last_emotion = emotion

            # ------------------------------------
            # SEND EMOTION TO PICO
            # ------------------------------------
            pico.write((emotion + "\n").encode())

            # ------------------------------------
            # VOICE OUTPUT USING winsound
            # ------------------------------------
            if emotion == "Happy":
                text = "Hi Sahithi, you look happy today!"
            elif emotion == "Sad":
                text = "Sahithi, don't worry, everything will be okay."
            elif emotion == "Angry":
                text = "Relax Sahithi, take a deep breath, calm down."
            else:
                text = f"Sahithi, your emotion is {emotion}"

            # Convert to speech
            tts = gTTS(text)
            tts.save("voice.wav")

            # Play using winsound
            winsound.PlaySound("voice.wav", winsound.SND_FILENAME)

            # Remove file after playing
            os.remove("voice.wav")

    cv2.imshow("Sahithi Emotion Bot", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
pico.close()