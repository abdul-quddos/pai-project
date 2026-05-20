import cv2
import numpy as np
import pickle
from tree_class import DecisionTreeFromScratch




def get_hand_contour(image):
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None, 0, None, 0, None
    
    largest_contour = max(contours, key=cv2.contourArea)
    contour_area = cv2.contourArea(largest_contour)
    
    hull = cv2.convexHull(largest_contour)
    hull_area = cv2.contourArea(hull)
    
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    return largest_contour, contour_area, hull, hull_area, (x, y, w, h)



def extract_features_from_image(image):

    contour, contour_area, hull, hull_area, bbox = get_hand_contour(image)
    
    if contour is None:
        return np.array([0] * 11)
    
    x, y, w, h = bbox
    img_h, img_w = image.shape[:2]
    total_pixels = img_h * img_w
    
    features = []
    
    normalized_area = contour_area / total_pixels
    features.append(normalized_area)
    
    if hull_area > 0:
        convexity = contour_area / hull_area
    else:
        convexity = 0
    features.append(convexity)
    
    bbox_area = w * h
    if bbox_area > 0:
        extent = contour_area / bbox_area
    else:
        extent = 0
    features.append(extent)
    
    perimeter = cv2.arcLength(contour, True)
    if perimeter > 0:
        circularity = 4 * np.pi * contour_area / (perimeter * perimeter)
    else:
        circularity = 0
    features.append(circularity)
    
    if min(w, h) > 0:
        eccentricity = max(w, h) / min(w, h)
    else:
        eccentricity = 1
    features.append(eccentricity)
    
    moments = cv2.moments(contour)
    hu_moments = cv2.HuMoments(moments).flatten()
    
    for i in range(4):
        if hu_moments[i] != 0:
            features.append(-np.sign(hu_moments[i]) * np.log10(abs(hu_moments[i])))
        else:
            features.append(0)
    
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    finger_count = 0
    
    if len(hull_indices) > 3 and hull_area > 0:
        defects = cv2.convexityDefects(contour, hull_indices)
        if defects is not None:
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                if d > 10000:
                    finger_count += 1
    features.append(min(finger_count, 5))
    
    if hull_area > 0:
        solidarity = contour_area / hull_area
    else:
        solidarity = 0
    features.append(solidarity)
    
    return np.array(features)




print("-" * 50)
print("loading trained model")
print("-" * 50)

try:
    with open('gesture_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    dt = model_data['tree']
    gesture_folders = model_data['gesture_folders']
    display_names = model_data.get('display_names', [name.replace("raw_", "") for name in gesture_folders])
    
    print(f" Model loaded successfully!")
    print(f" Gestures: {display_names}")
    print(f" Total classes: {len(display_names)}")
    
except FileNotFoundError:
    print(" Error: 'gesture_model.pkl' not found!")
    print(" Please run 'python decision_tree.py' first to train the model.")
    exit()




print("\n" + "-" * 50)
print("starting webcam prediction")
print("-" * 50)
print("Instructions:")
print("  - Place your hand inside the GREEN BOX")
print("  - Press SPACE to capture and predict")
print("  - Press 'q' to quit")
print("-" * 50)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Error: Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame")
        break
    
    h, w = frame.shape[:2]
    
    box_size = 300
    box_x = (w - box_size) // 2
    box_y = (h - box_size) // 2
    
    display_frame = frame.copy()
    cv2.rectangle(display_frame, (box_x, box_y), (box_x + box_size, box_y + box_size), (0, 255, 0), 3)
    
    cv2.putText(display_frame, "Place hand in GREEN BOX", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(display_frame, "Press SPACE to predict | Press q to quit", 
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.imshow("Hand Gesture Recognition", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        break
    
    if key == ord(' '):
        roi = frame[box_y:box_y + box_size, box_x:box_x + box_size]
        
        roi_resized = cv2.resize(roi, (200, 200))
        
        features = extract_features_from_image(roi_resized)
        
        prediction = dt.predict_one(features, dt.root)
        gesture_name = display_names[prediction]
        
        result_frame = frame.copy()
        
        cv2.rectangle(result_frame, (50, 50), (550, 150), (0, 0, 0), -1)
        cv2.rectangle(result_frame, (50, 50), (550, 150), (0, 255, 0), 3)
        
        cv2.putText(result_frame, f"Prediction: {gesture_name}", (70, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        contour, _, _, _, _ = get_hand_contour(roi_resized)
        if contour is not None:
            contour_display = roi_resized.copy()
            cv2.drawContours(contour_display, [contour], -1, (0, 255, 0), 2)
            cv2.imshow("Hand Contour Detected", contour_display)
        
        cv2.imshow("Hand Gesture Recognition", result_frame)
        cv2.waitKey(2500)  
        cv2.destroyWindow("Hand Contour Detected")

cap.release()
cv2.destroyAllWindows()
print("\nAllah Hafiz")