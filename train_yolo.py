from ultralytics import YOLO
import os
import shutil

# --- Configuration ---
# NOTE: Ensure your DATA_YAML_PATH points to a file that includes the 'test' split.
# Your bdd100k.yaml must now look like this:
# path: /path/to/your/bdd100k_yolo_dataset
# train: images/train
# val: images/val
# test: images/test  <-- NEW REQUIRED SPLIT
# nc: 7
# names: [...]
DATA_YAML_PATH = "../bdd100k_dataset/output/bdd100k_ultralytics.yaml"

MODEL_WEIGHTS = 'yolo11m.pt'
NUM_EPOCHS = 100
IMG_SIZE = 640
BATCH_SIZE = 16
DEVICE = 0
RUN_NAME = 'yolo11_bdd100k_vehicle_detection'

# --- Training and Validation Function ---
def train_yolov11_model():
    """
    Loads, trains, and tests the YOLOv11 model, reporting key metrics.
    """
    if not os.path.exists(DATA_YAML_PATH):
        print(f"ERROR: Dataset YAML file not found at {DATA_YAML_PATH}")
        print("Please ensure you've created the bdd100k.yaml file with train/val/test splits.")
        return

    # 1. Load the pre-trained model
    print(f"Loading model: {MODEL_WEIGHTS}")
    model = YOLO(MODEL_WEIGHTS)
    
    # 2. Start the training process
    print("\n--- Starting Training (Plots will be generated automatically) ---")
    
    # Ultralytics model.train() automatically saves:
    # - Loss and accuracy graphs (results.png)
    # - Confusion Matrix (confusion_matrix.png)
    # - Precision-Recall Curve (PR_curve.png)
    # All plots are saved in the runs/detect/{RUN_NAME} directory.
    results = model.train(
        data=DATA_YAML_PATH,
        epochs=NUM_EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        name=RUN_NAME
    )

    print("\n--- Training Complete ---")
    
    # 3. Load the BEST model weights found during training
    # The 'best.pt' model is automatically saved to the run directory
    


if __name__ == "__main__":
    train_yolov11_model()