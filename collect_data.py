import cv2
import os
import time

print("Creating custom dataset folders...")
os.makedirs('custom_dataset/fall', exist_ok=True)
os.makedirs('custom_dataset/no_fall', exist_ok=True)

cap = cv2.VideoCapture(0)

# --- AUTOMATION SETTINGS ---
TARGET_COUNT = 100      # How many images to take per session
INTERVAL_SECONDS = 1.0  # Time between each photo

# State trackers
recording_mode = None   # Can be 'n' (normal) or 'f' (fall)
images_captured = 0
last_capture_time = 0

print("\n--- AUTOMATED INSTRUCTIONS ---")
print(f"Press 'n' to start an automated NORMAL capture ({TARGET_COUNT} images, 1 per second).")
print(f"Press 'f' to start an automated FALL capture ({TARGET_COUNT} images, 1 per second).")
print("Press 'c' to CANCEL a recording in progress.")
print("Press 'q' to quit the program.")

while True:
    ret, frame = cap.read()
    if not ret: break

    current_time = time.time()
    key = cv2.waitKey(1) & 0xFF

    # --- KEYBOARD CONTROLS ---
    if key == ord('n') and recording_mode is None:
        recording_mode = 'n'
        images_captured = 0
        last_capture_time = current_time
        print("\n[STARTED] Recording Normal Activity...")
        
    elif key == ord('f') and recording_mode is None:
        recording_mode = 'f'
        images_captured = 0
        last_capture_time = current_time
        print("\n[STARTED] Recording Fall Scenarios...")
        
    elif key == ord('c') and recording_mode is not None:
        recording_mode = None
        print("\n[CANCELLED] Recording stopped.")
        
    elif key == ord('q'):
        break

    # --- AUTOMATED CAPTURE LOGIC ---
    if recording_mode is not None:
        # Check if 1 second has passed since the last photo
        if (current_time - last_capture_time) >= INTERVAL_SECONDS:
            
            # 1. Process and save the image
            resized = cv2.resize(frame, (224, 224))
            timestamp = int(current_time) # Unique filename
            
            if recording_mode == 'n':
                cv2.imwrite(f'custom_dataset/no_fall/mac_normal_{timestamp}.jpg', resized)
            elif recording_mode == 'f':
                cv2.imwrite(f'custom_dataset/fall/mac_fall_{timestamp}.jpg', resized)
                
            # 2. Update trackers
            images_captured += 1
            last_capture_time = current_time
            
            # 3. Check if we reached the goal
            if images_captured >= TARGET_COUNT:
                print(f"[FINISHED] Captured {TARGET_COUNT} images for mode '{recording_mode}'.")
                recording_mode = None

    # --- ON-SCREEN UI ---
    if recording_mode == 'n':
        cv2.putText(frame, f"RECORDING NORMAL: {images_captured}/{TARGET_COUNT}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    elif recording_mode == 'f':
        cv2.putText(frame, f"RECORDING FALL: {images_captured}/{TARGET_COUNT}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    else:
        cv2.putText(frame, "IDLE - Press 'n' or 'f' to start", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('Automated Data Collector', frame)

cap.release()
cv2.destroyAllWindows()