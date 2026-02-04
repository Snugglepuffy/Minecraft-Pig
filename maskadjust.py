import cv2
import numpy as np

cap = cv2.VideoCapture(0)

def nothing(x):
    pass

# Create control window
cv2.namedWindow("Controls")

# Hue range (OpenCV: 0–179)
cv2.createTrackbar("H Min", "Controls", 0, 179, nothing)
cv2.createTrackbar("H Max", "Controls", 7, 179, nothing)

# Saturation range (0–255)
cv2.createTrackbar("S Min", "Controls", 99, 255, nothing)
cv2.createTrackbar("S Max", "Controls", 255, 255, nothing)

# Value (brightness) range (0–255)
cv2.createTrackbar("V Min", "Controls", 0, 255, nothing)
cv2.createTrackbar("V Max", "Controls", 255, 255, nothing)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (320, 240))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Read slider positions
    h_min = cv2.getTrackbarPos("H Min", "Controls")
    h_max = cv2.getTrackbarPos("H Max", "Controls")
    s_min = cv2.getTrackbarPos("S Min", "Controls")
    s_max = cv2.getTrackbarPos("S Max", "Controls")
    v_min = cv2.getTrackbarPos("V Min", "Controls")
    v_max = cv2.getTrackbarPos("V Max", "Controls")

    lower = np.array([h_min, s_min, v_min])
    upper = np.array([h_max, s_max, v_max])

    # Create mask
    mask = cv2.inRange(hsv, lower, upper)

    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Apply mask to original frame for visualization
    result = cv2.bitwise_and(frame, frame, mask=mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        # Compute area of blob in pixels
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect_ratio = h / w if w > 0 else 0
        aspect_ratio2 = w / h if h > 0 else 0
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        
        if 5000>area > 25 and (2<aspect_ratio or aspect_ratio2>2):
            # Get bounding rectangle around the blob
            

            # Compute center of detected object
            cx = x + w // 2
            cy = y + h // 2

            # Draw bounding box on original frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Draw center point
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # Output approximate location

    cv2.imshow("Original", frame)
    cv2.imshow("Mask", mask)
    cv2.imshow("Masked Result", result)


    # Print values when you press 'p'
    key = cv2.waitKey(1)
    if key == ord('p'):
        print("Lower HSV:", lower)
        print("Upper HSV:", upper)
    if key == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
