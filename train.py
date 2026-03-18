from ultralytics import YOLO

def train_model():
    # Load a pretrained YOLOv8 model
    # We use YOLOv8n (nano) because it is lightweight and fits easily in 4GB VRAM
    model = YOLO("yolov8n.pt") 
    
    # Path to the unified dataset YAML file
    data_yaml_path = "c:/New folder (3)/combined_dataset/data.yaml"
    
    print(f"Starting training on {data_yaml_path}...")
    
    # Train the model
    # Optimizer and memory settings for 4GB VRAM:
    # batch=8 to avoid Out of Memory (OOM) errors on GTX 3050 4GB
    # imgsz=640 is the standard size
    # workers=2 (or 4) prevents excessive RAM usage
    # epochs=50 (you can increase this later if needed)
    results = model.train(
        data=data_yaml_path,
        epochs=50,
        imgsz=640,
        batch=8,           # Small batch size for 4GB GPU
        device=0,          # 0 targets the first GPU (GTX 3050)
        workers=4,         # Number of dataloader workers
        project="runs/detect",
        name="yolov8_bottles",
        patience=10        # Early stopping if no improvement
    )
    
    print("Training finished!")
    
    # The evaluation metrics (mAP, precision, recall) are automatically
    # computed and saved by Ultralytics in the runs/detect/yolov8_bottles directory.
    print("Metrics are saved in 'runs/detect/yolov8_bottles/results.csv'")

if __name__ == "__main__":
    train_model()
