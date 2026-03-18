import cv2
from ultralytics import YOLO
from collections import defaultdict
import time

def run_inference(source=r"C:\Users\Nadhu\Downloads\10374966-hd_1920_1080_30fps.mp4"):
    model_path = "runs/detect/yolov8_bottles/weights/best.pt"

    try:
        model = YOLO(model_path)
        print(f"Loaded trained model from {model_path}")
    except Exception as e:
        print(f"Warning: Could not load {model_path}. Using base yolov8n.pt for demonstration.")
        print(f"Error details: {e}")
        model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {source}.")
        return

    prev_time = time.time()

    print("\n--- INFERENCE STARTED ---")
    print("Press 'q' or 'ESC' to quit the application.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=0.5, verbose=False)
        result = results[0]

        class_counts = defaultdict(int)
        boxes = result.boxes

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]

            class_counts[class_name] += 1

            caption = f"{class_name} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, caption, (x1, max(10, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        y_offset = 30
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        y_offset += 30

        cv2.putText(frame, "Total Count per class:", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_offset += 30

        for class_name, count in class_counts.items():
            text = f"{class_name}: {count}"
            cv2.putText(frame, text, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y_offset += 25

        cv2.imshow('YOLOv8 Real-Time Object Detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_inference()