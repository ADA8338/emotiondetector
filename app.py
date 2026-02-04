# --- IMPORTS AND INITIALIZATIONS ---
import cv2
import numpy as np
import os
import pyttsx3
import time
import warnings
warnings.filterwarnings('ignore')  # Suppress non-critical warnings

print("Step 1: Preparing OpenCV and system components...")

# --- Configuration Constants ---
DEEPFACE_ANALYSIS_INTERVAL = 10  # Analyze emotions every 10 frames for better performance
WEBCAM_ID = 0                    # Use 0 for the default webcam

# --- OpenCV Video Capture Setup ---
cap = cv2.VideoCapture(WEBCAM_ID)
if not cap.isOpened():
    print(f"Error: Could not open webcam with ID {WEBCAM_ID}.")
    exit()

# --- Text-to-Speech (TTS) Engine Setup ---
tts_engine = pyttsx3.init()

# --- AI Warm-up Image Creation ---
warm_up_image_path = "warm_up_temp.jpg"
try:
    # Create a small blank image for the AI to analyze on startup
    warm_up_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(warm_up_image_path, warm_up_frame)
    print("Temporary warm-up image created successfully.")
except Exception as e:
    print(f"A critical error occurred with OpenCV: {e}")
    cap.release()  # Release camera resource before exiting
    exit()

# --- PART 2: AI LIBRARY IMPORT ---
print("Step 2: Importing AI libraries...")
try:
    from deepface import DeepFace
    print("AI libraries imported.")
except ImportError as e:
    print(f"Failed to import DeepFace: {e}")
    print("Please install DeepFace using: pip install deepface")
    cap.release()
    exit()
except Exception as e:
    print(f"Unexpected error during import: {e}")
    cap.release()
    exit()

# --- PART 3: AI MODEL WARM-UP ---
print("Step 3: Initializing AI model... this may take a moment.")
try:
    # Analyze the blank image to pre-load the model into memory
    DeepFace.analyze(img_path=warm_up_image_path, actions=['emotion'], enforce_detection=False)
    print("Initialization complete.")
except Exception as e:
    print(f"An error occurred during DeepFace initialization: {e}")
finally:
    # Clean up the temporary file
    if os.path.exists(warm_up_image_path):
        os.remove(warm_up_image_path)

# --- PART 4: APPLICATION SETUP ---
# Load Haar Cascade for face detection (faster than AI for just finding faces)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Setup MediaPipe for hand gesture detection with error handling
hand_gesture_enabled = False
mp_hands = None
hands = None
mp_draw = None
tip_ids = [4, 8, 12, 16, 20]

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.5)
    mp_draw = mp.solutions.drawing_utils
    hand_gesture_enabled = True
    print("Hand gesture detection enabled.")
except Exception as e:
    print(f"MediaPipe initialization failed: {e}")
    print("Hand gesture detection will be disabled.")

# --- PART 5: LIVE DETECTION LOOP ---
print("\n--- Starting Live Detection ---")
print("Press 'q' in the video window to quit.")

# State management variables for the main loop
frame_count = 0
last_known_emotion = "neutral"
last_spoken_emotion = None  # Prevents TTS spam

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame. Exiting.")
        break

    frame_count += 1
    
    # --- Emotion Detection Logic (Throttled for Performance) ---
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if frame_count % DEEPFACE_ANALYSIS_INTERVAL == 0:
        for (x, y, w, h) in faces:
            try:
                face_roi = frame[y:y+h, x:x+w]
                if face_roi.shape[0] > 0 and face_roi.shape[1] > 0:
                    analysis = DeepFace.analyze(img_path=face_roi, actions=['emotion'], enforce_detection=False)
                    last_known_emotion = analysis[0]['dominant_emotion']
            except Exception as e:
                print(f"Error during emotion analysis: {e}")

    # --- TTS Feedback Logic ---
    feedback_text = ""
    if last_known_emotion == 'sad' and last_spoken_emotion != 'sad':
        feedback_text = "You seem sad."
        last_spoken_emotion = 'sad'
    elif last_known_emotion == 'angry' and last_spoken_emotion != 'angry':
        feedback_text = "You seem angry."
        last_spoken_emotion = 'angry'
    elif last_known_emotion not in ['sad', 'angry']:
        last_spoken_emotion = None

    if feedback_text:
        tts_engine.say(feedback_text)
        tts_engine.runAndWait()

    # --- Drawing and Display Logic ---
    for (x, y, w, h) in faces:
        color = (0, 255, 0)  # Default green
        if last_known_emotion == 'sad': 
            color = (255, 0, 0)  # Blue for sad
        elif last_known_emotion == 'angry': 
            color = (0, 0, 255)  # Red for angry
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, last_known_emotion.capitalize(), (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # --- Hand Gesture Logic (only if enabled) ---
    if hand_gesture_enabled:
        try:
            rgb_frame_hand = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame_hand)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    lm_list = []
                    for id, lm in enumerate(hand_landmarks.landmark):
                        h_img, w_img, _ = frame.shape
                        cx, cy = int(lm.x * w_img), int(lm.y * h_img)
                        lm_list.append([id, cx, cy])
                    if lm_list:
                        fingers = []
                        # Thumb
                        if lm_list[tip_ids[0]][1] > lm_list[tip_ids[0] - 1][1]: 
                            fingers.append(1)
                        else: 
                            fingers.append(0)
                        # Other fingers
                        for id in range(1, 5):
                            if lm_list[tip_ids[id]][2] < lm_list[tip_ids[id] - 2][2]: 
                                fingers.append(1)
                            else: 
                                fingers.append(0)
                        
                        cv2.putText(frame, f"Fingers: {fingers.count(1)}", (30, 70), 
                                   cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
        except Exception as e:
            print(f"Hand gesture detection error: {e}")
            hand_gesture_enabled = False  # Disable on error

    # --- Display the frame on screen ---
    cv2.imshow('Live Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- PART 6: CLEANUP ---
print("Exiting application...")
cap.release()
cv2.destroyAllWindows()