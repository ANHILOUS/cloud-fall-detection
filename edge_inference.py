import cv2
import numpy as np
import tensorflow as tf
import time
import requests 
import json     

# --- AWS CONFIGURATION ---
# Paste your API Gateway Invoke URL here
API_URL = "https://3yp2vy0r7h.execute-api.us-east-1.amazonaws.com/PROD"

# Cooldown timer to prevent API spam (sends max 1 alert per 10 seconds)
last_alert_time = 0  
COOLDOWN_SECONDS = 10

print("Loading Model...")
model = tf.keras.models.load_model('cloud_fall_detection_model.keras')
print("Model Loaded Successfully!")

class_names = ['FALL DETECTED', 'Normal Activity']
cap = cv2.VideoCapture(0)

print("Starting video stream. Press 'q' to quit.")

while True:
    start_time = time.time()
    
    ret, frame = cap.read()
    if not ret: 
        print("Failed to grab frame")
        break

    # 1. Preprocess the frame
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized_frame = cv2.resize(rgb_frame, (224, 224))
    input_array = np.expand_dims(resized_frame, axis=0)

    # 2. Run Inference
    raw_output = model.predict(input_array, verbose=0)
    prediction = float(raw_output)
    
    class_index = 0 if prediction < 0.5 else 1
    confidence = (1.0 - prediction) if class_index == 0 else prediction
    current_status = class_names[class_index]

    # --- AWS INTEGRATION BLOCK ---
    current_time = time.time()
    
    # Only trigger API if Fall is detected AND the cooldown has passed
    if current_status == 'FALL DETECTED' and (current_time - last_alert_time) > COOLDOWN_SECONDS:
        print("🚨 Fall Detected locally! Transmitting to AWS...")
        
        payload = {
            "device_id": "harshwardhan_macbook_edge",
            "status": current_status,
            "confidence": confidence
        }
        
        try:
            # Force headers to ensure API Gateway parses the JSON correctly
            headers = {'Content-Type': 'application/json'}
            response = requests.post(API_URL, json=payload, headers=headers)
            
            # Print the exact response from AWS
            print(f"AWS Response Code: {response.status_code}")
            print(f"AWS Message: {response.text}")
            
            # Reset cooldown
            last_alert_time = current_time
        except Exception as e:
            print(f"Failed to connect to AWS: {e}")
    # -----------------------------

    # 3. Calculate Inference Speed
    inference_ms = (time.time() - start_time) * 1000

    # 4. Draw the UI
    color = (0, 0, 255) if class_index == 0 else (0, 255, 0) 
    
    cv2.putText(frame, f"{current_status} ({confidence*100:.1f}%)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.putText(frame, f"Speed: {inference_ms:.1f} ms", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow('Edge-to-Cloud Pipeline', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()