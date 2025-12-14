from ultralytics import YOLO
import os
import shutil

DATA_YAML_PATH = "../bdd100k_dataset/output/bdd100k_ultralytics.yaml"
RUN_NAME = 'yolo11_bdd100k_vehicle_detection'

# --- Utility Function to Calculate F1 Score ---
def calculate_f1_score(precision, recall):
    """
    Calculates the F1 Score (harmonic mean of Precision and Recall).
    F1 = 2 * (P * R) / (P + R)
    """
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def test_yolov11_model():
    """
    Tests the YOLOv11 model on the validation dataset and computes precision, recall, and F1-score.
    """
     # Load validation dataset
    run_dir = os.path.join('runs', 'detect', RUN_NAME)
    final_model_path = os.path.join(run_dir, 'weights', 'best.pt')
    
    if not os.path.exists(final_model_path):
        print(f"ERROR: Could not find the best trained weights at {final_model_path}")
        return

    best_model = YOLO(final_model_path)
    print(f"Loaded best model from: {final_model_path}")

    # 4. Run validation on the dedicated TEST set
    # The 'split='test'' argument explicitly targets the test data split defined in the YAML.
    print("\n--- Running Final Evaluation on TEST Set ---")
    
    # model.val() computes metrics including mAP, Precision (mp), and Recall (mr)
    test_metrics = best_model.val(
        split='test',  # Evaluate on the 'test' split defined in the YAML
        data=DATA_YAML_PATH # Ensure the correct YAML is used
    )
    
    # 5. Report Results (Accuracy, mAP, and F1 Score)
    
    # mAP is the standard object detection "accuracy" metric
    map50 = test_metrics.box.map50     # Mean Average Precision at IoU=0.5
    map50_95 = test_metrics.box.map    # Mean Average Precision across IoU 0.5 to 0.95

    # Precision and Recall (mean across all classes)
    mean_precision = test_metrics.box.mp
    mean_recall = test_metrics.box.mr
    
    # Calculate F1-Score manually from mean precision and recall
    f1_score = calculate_f1_score(mean_precision, mean_recall)

    print("\n========== FINAL TEST SET RESULTS ==========")
    print(f"Run Results Folder: {run_dir}")
    print(f"Mean Average Precision (mAP@0.5): {map50:.4f}")
    print(f"Mean Average Precision (mAP@0.5:0.95): {map50_95:.4f}")
    print("------------------------------------------")
    print(f"Mean Precision (P): {mean_precision:.4f}")
    print(f"Mean Recall (R): {mean_recall:.4f}")
    print(f"F1 Score (@ Optimal Threshold): {f1_score:.4f}")
    print("==========================================")
    results = best_model.predict(source="../bdd100k_dataset/test/cad03998-e6cc2ae6.jpg", save=True, conf=0.25)
    print("\n--- Inference Complete on Sample Image ---")
    print("\n✅ All training and validation plots were saved in the 'runs' directory.")