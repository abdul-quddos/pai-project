import os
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


def augment_image(image, gesture_name):
    
    augmented = []
    
    augmented.append(image)
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * 1.2, 0, 255).astype(np.uint8)
    brighter = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    augmented.append(brighter)
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * 0.8, 0, 255).astype(np.uint8)
    darker = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    augmented.append(darker)
    
    h, w = image.shape[:2]
    center = (w//2, h//2)
    for angle in [-5, 5]:
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, matrix, (w, h))
        augmented.append(rotated)
    
    directional_gestures = ['index_left', 'index_right']
    
    is_directional = False
    for dir_gest in directional_gestures:
        if dir_gest in gesture_name:
            is_directional = True
            break
    
    if not is_directional:
        flipped = cv2.flip(image, 1)
        augmented.append(flipped)
    
    return augmented

def load_dataset(dataset_path):
    all_items = os.listdir(dataset_path)
    
    gesture_folders = []
    for item in all_items:
        item_path = os.path.join(dataset_path, item)
        if os.path.isdir(item_path) and item.startswith('raw_'):
            gesture_folders.append(item)
    gesture_folders.sort()
    
    print("Found these gesture folders:")
    for i, folder in enumerate(gesture_folders):
        print(f"  {i}. {folder}")
    
    X = []  
    y = []  
    
    for label, folder in enumerate(gesture_folders):
        folder_path = os.path.join(dataset_path, folder)
        
        all_files = os.listdir(folder_path)
        image_files = []
        for f in all_files:
            if f.endswith('.jpg') or f.endswith('.jpeg') or f.endswith('.png'):
                image_files.append(f)
        
        print(f"\nLoading {folder}: {len(image_files)} images")
        
        for image_file in image_files:
            image_path = os.path.join(folder_path, image_file)
            img = cv2.imread(image_path)
            
            if img is not None:
                for aug_img in augment_image(img, folder):
                    features = extract_features_from_image(aug_img)
                    X.append(features)
                    y.append(label)
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n{'-'*50}")
    print(f"Total images loaded: {len(X)}")
    print(f"Number of features per image: {X.shape[1]}")
    print(f"Number of classes: {len(gesture_folders)}")
    print(f"{'-'*50}")
    
    return X, y, gesture_folders




print("-" * 60)
print("Hand Gesture Recognition -- Abdul Quddos(BSCS24002)")
print("-" * 60)

dataset_path = r"C:\Abdul-Quddos\ITU\Semester-4\Programming for AI\Projects\hand_gesture_project\dataset"

X, y, gesture_folders = load_dataset(dataset_path)

np.random.seed(42)
indices = np.random.permutation(len(X))
split_idx = int(0.8 * len(X))
train_idx = indices[:split_idx]
test_idx = indices[split_idx:]

X_train = X[train_idx]
y_train = y[train_idx]
X_test = X[test_idx]
y_test = y[test_idx]

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print("\n" + "-" * 60)
print("Training ")
print("-" * 60)

dt = DecisionTreeFromScratch(max_depth=10, min_samples_split=5)
dt.fit(X_train, y_train)

train_acc = dt.accuracy(X_train, y_train)
test_acc = dt.accuracy(X_test, y_test)

print(f"\n{'-'*60}")
print(f"Training  Accuracy: {train_acc * 100:.2f}%")
print(f"Testing  Accuracy: {test_acc * 100:.2f}%")
print(f"{'-'*60}")

predictions = dt.predict(X_test)
n_classes = len(gesture_folders)
confusion_matrix = np.zeros((n_classes, n_classes), dtype=int)

for i in range(len(y_test)):
    confusion_matrix[y_test[i]][predictions[i]] += 1

print("\n" + "-" * 60)
print("Confusion Matrix")
print("-" * 60)

display_names = []
for name in gesture_folders:
    display_name = name.replace("raw_", "")
    display_names.append(display_name)

print("\nActual \\ Predicted", end=" ")
for name in display_names:
    print(f"{name:12}", end=" ")
print()
print("-" * (15 + 13 * len(display_names)))

for i in range(n_classes):
    print(f"{display_names[i]:18}", end=" ")
    for j in range(n_classes):
        print(f"{confusion_matrix[i][j]:12}", end=" ")
    print()

print("\n" + "-" * 60)
print(f"Final Accuracy(test): {test_acc * 100:.2f}%")
print("-" * 60)

model_data = {
    'tree': dt,
    'gesture_folders': gesture_folders,
    'display_names': display_names
}

with open('gesture_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\nModel saved as 'gesture_model.pkl'")
