from ultralytics import YOLO
import cv2

# Load base pretrained nano model (downloads automatically first run)
model = YOLO("yolov8n.pt")

# Load image
img_path = "Wierd_Carrot.jpg"
img = cv2.imread(img_path)

# Run inference
results = model(img)

# Show detections
for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        print(f"Detected: {label} ({conf:.2f})")

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

cv2.imshow("YOLO Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
