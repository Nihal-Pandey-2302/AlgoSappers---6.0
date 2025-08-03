# =============================================================================
# ## Section 0: Setup, Imports, and Configuration
# =============================================================================
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from ultralytics import YOLO
import numpy as np
import cv2
import os
import glob
import matplotlib.pyplot as plt
import yaml
from tqdm import tqdm

# --- ⚙️ MASTER CONFIGURATION ⚙️ ---
# Use these flags to control which parts of the script run
run_ssl = False         # Set to False
run_finetune = False    # Set to False
run_demo = True  

# --- Path Configuration (UPDATED for HackByte_Dataset structure) ---
DATASET_PATH = 'HackByte_Dataset' # UPDATED
SSL_BACKBONE_SAVE_PATH = 'ssl_backbone/yolov8n_backbone_ssl.pt'
FINETUNED_MODEL_DIR = 'runs/detect/finetune_with_ssl'
BEST_MODEL_PATH = os.path.join(FINETUNED_MODEL_DIR, 'weights/best.pt')
DEMO_OUTPUT_PATH = 'final_demo/uncertainty_demo.jpg'
CONFIG_YAML_PATH = 'hackathon_config.yaml'

# --- Hyperparameter Configuration (Adjusted for GTX 1650 - 4GB VRAM) ---
SSL_EPOCHS = 30
SSL_BATCH_SIZE = 8
FINETUNE_EPOCHS = 75
FINETUNE_BATCH_SIZE = 8
IMG_SIZE = 416

# --- System Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if not torch.cuda.is_available():
    print("⚠️ WARNING: CUDA not available. Training will be very slow.")

os.makedirs('ssl_backbone', exist_ok=True)
os.makedirs(os.path.dirname(DEMO_OUTPUT_PATH), exist_ok=True)

# =============================================================================
# ## Section 1: Pillar I - SSL Backbone Pre-training
# =============================================================================

# --- 1.1: Dataset and Augmentations for SSL ---
class ContrastiveTransformations:
    def __init__(self, size=IMG_SIZE):
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((size, size)),
            transforms.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.3),
            transforms.RandomPerspective(distortion_scale=0.4, p=0.5),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    def __call__(self, x):
        return self.transform(x), self.transform(x)

class UnlabeledDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.transform(image)

# --- 1.2: SimCLR Model and Loss Function ---
class SimCLR(torch.nn.Module):
    def __init__(self, backbone, proj_dim=128):
        super().__init__()
        self.backbone = backbone
        backbone_out_features = 256 # For yolov8n
        self.projection_head = torch.nn.Sequential(
            torch.nn.Linear(backbone_out_features, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, proj_dim)
        )
    def forward(self, x):
    # The yolov8 backbone returns a list of feature maps.
    # For our purpose, we only need the final output.
        features = self.backbone(x)

    # The adaptive_avg_pool2d expects a 4D tensor: (batch, channels, height, width)
    # 'features' is already in this format from the backbone
        pooled_features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
    
    # Now, flatten the pooled features to 2D: (batch, channels)
        flattened_features = pooled_features.view(features.shape[0], -1)
    
    # Pass through the projection head
        return self.projection_head(flattened_features)

def nt_xent_loss(out1, out2, temperature=0.5):
    out = torch.cat([out1, out2], dim=0)
    n_samples = len(out)
    out = torch.nn.functional.normalize(out, dim=1)
    cov = torch.mm(out, out.t().contiguous())
    sim = torch.exp(cov / temperature)
    mask = ~torch.eye(n_samples, device=sim.device).bool()
    sim = sim.masked_select(mask).view(n_samples, -1)
    pos_sim = torch.exp(torch.sum(out1 * out2, dim=-1) / temperature)
    pos_sim = torch.cat([pos_sim, pos_sim], dim=0)
    loss = -torch.log(pos_sim / sim.sum(dim=-1))
    return loss.mean()

# --- 1.3: SSL Training Loop Function ---
def run_ssl_training():
    print("\n--- Starting Pillar 1: SSL Backbone Pre-training ---")
    
    all_image_paths = []
# Define the base path to the data directory
    data_base_path = os.path.join(DATASET_PATH, 'data')

# Walk through train, val, and test directories
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(data_base_path, split, 'images')
        if os.path.isdir(split_path):
            for img_file in os.listdir(split_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    all_image_paths.append(os.path.join(split_path, img_file))

# --- CRITICAL CHECK ---
    if not all_image_paths:
        print(f"🚨 CRITICAL ERROR: No images found! 🚨")
        print(f"I looked for images in subfolders (train/images, val/images, test/images) of this directory:")
        print(f"'{os.path.abspath(data_base_path)}'")
        print("Please check that your DATASET_PATH is correct and that images exist in the specified subdirectories.")
        exit() # Stop the script
# --- End of check ---

    print(f"Found {len(all_image_paths)} total images for SSL pre-training.")

    full_yolo_model = YOLO('yolov8n.pt').model
    backbone = torch.nn.Sequential(*list(full_yolo_model.children())[0][:10])
    ssl_model = SimCLR(backbone).to(device)

    ssl_dataset = UnlabeledDataset(all_image_paths, transform=ContrastiveTransformations())
    ssl_loader = DataLoader(ssl_dataset, batch_size=SSL_BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    optimizer = torch.optim.Adam(ssl_model.parameters(), lr=1e-3)
    
    print(f"Starting SSL training for {SSL_EPOCHS} epochs... This will take a while.")
    for epoch in range(SSL_EPOCHS):
        total_loss = 0
        loop = tqdm(ssl_loader, desc=f"Epoch {epoch+1}/{SSL_EPOCHS}", leave=True)
        for (img1, img2) in loop:
            img1, img2 = img1.to(device), img2.to(device)
            optimizer.zero_grad()
            z1, z2 = ssl_model(img1), ssl_model(img2)
            loss = nt_xent_loss(z1, z2)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())
    
    torch.save(ssl_model.backbone.state_dict(), SSL_BACKBONE_SAVE_PATH)
    print(f"✅ SSL Backbone pre-training complete. Model saved to '{SSL_BACKBONE_SAVE_PATH}'")

# =============================================================================
# ## Section 2: Pillar II - Fine-tuning with SSL Backbone
# =============================================================================
def run_finetuning():
    print("\n--- Starting Pillar 2: Fine-tuning with SSL Backbone ---")
    
    # --- 2.1: Configure the Dataset YAML ---
    # NEW: Automatically read class names from classes.txt
    class_names = []
    with open(os.path.join(DATASET_PATH, 'classes.txt'), 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    class_map = {i: name for i, name in enumerate(class_names)}
    print(f"Found classes: {class_map}")

    # UPDATED: Correct paths for train/val/test splits
    dataset_yaml_content = {
        'path': os.path.abspath(DATASET_PATH),
        'train': os.path.join('data', 'train', 'images'),
        'val': os.path.join('data', 'val', 'images'),
        'test': os.path.join('data', 'test', 'images'),
        'names': class_map
    }
    with open(CONFIG_YAML_PATH, 'w') as f:
        yaml.dump(dataset_yaml_content, f, default_flow_style=False)
    print(f"Generated '{CONFIG_YAML_PATH}'")

    # --- 2.2: Fine-tuning the Model ---
    model = YOLO('yolov8n.yaml')
    
    try:
        ssl_weights = torch.load(SSL_BACKBONE_SAVE_PATH)
        model.load_state_dict(ssl_weights, strict=False)
        print("Successfully loaded SSL backbone weights into YOLOv8 model.")
    except Exception as e:
        print(f"⚠️ Could not load SSL weights from '{SSL_BACKBONE_SAVE_PATH}'. Starting with default weights. Error: {e}")

    print("\nStarting fine-tuning...")
    model.train(
        data=CONFIG_YAML_PATH,
        epochs=FINETUNE_EPOCHS,
        batch=FINETUNE_BATCH_SIZE,
        imgsz=IMG_SIZE,
        project=os.path.dirname(FINETUNED_MODEL_DIR),
        name=os.path.basename(FINETUNED_MODEL_DIR),
        exist_ok=True,
        patience=20
    )
    print(f"✅ Model fine-tuning complete. Best model saved in '{BEST_MODEL_PATH}'")

# =============================================================================
# ## Section 3: Pillar III - Evaluation and Proactive Safety System Demo
# =============================================================================
# =============================================================================
# ## Section 3.A: CORRECTED Prediction Function
# =============================================================================
# This new function runs a standard prediction and uses the model's confidence
# score as a proxy for uncertainty to avoid library conflicts.

def get_predictions_with_confidence(model_path, image):
    """
    Performs a standard prediction and formats the output to include a
    'pseudo-uncertainty' score derived from the confidence level.
    Uncertainty = 1.0 - Confidence.
    """
    model = YOLO(model_path)
    
    # Run a standard, reliable prediction in eval mode
    model.model.eval()
    
    # Get the results
    final_result = model(image, verbose=False)[0]
    final_boxes = final_result.boxes.data.clone() # xyxy, conf, cls

    if final_boxes.numel() == 0:
        return final_result, torch.empty((0, 8))

    # Create a pseudo-uncertainty score
    # We will use (1.0 - confidence) for both class and location uncertainty for the demo
    confidence_scores = final_boxes[:, 4].unsqueeze(1) # Get the confidence column
    uncertainty_scores = 1.0 - confidence_scores

    # Combine original boxes with pseudo-uncertainty: [x1, y1, x2, y2, conf, cls, cls_unc, loc_unc]
    # We use the same score for both uncertainty types for simplicity in visualization
    final_output = torch.cat([final_boxes, uncertainty_scores, uncertainty_scores], dim=1)

    return final_result, final_output

# COPY AND REPLACE THE ENTIRE FUNCTION WITH THIS FINAL VERSION

def run_evaluation_and_demo():
    print("\n--- Starting Pillar 3: Evaluation and Demo ---")
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"🚨 Error: Best model not found at '{BEST_MODEL_PATH}'. Please run the fine-tuning step first.")
        return

    # --- 3.B.1: Standard mAP Evaluation ---
    print("\nRunning final mAP evaluation on the test set...")
    model = YOLO(BEST_MODEL_PATH)
    metrics = model.val(data=CONFIG_YAML_PATH, split='test', plots=True)
    print("mAP@0.5 score is in the printed 'metrics' object above. Plots saved to a new 'val' folder in runs/detect/")

    # --- 3.B.2: Visual Demo with Uncertainty ---
    print("\nGenerating visual demo with uncertainty...")
    
    test_image_paths = []
    test_images_dir = os.path.join(DATASET_PATH, 'data', 'test', 'images')
    if os.path.isdir(test_images_dir):
        for img_file in os.listdir(test_images_dir):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                test_image_paths.append(os.path.join(test_images_dir, img_file))

    if not test_image_paths:
        print(f"🚨 Error: No test images found in '{test_images_dir}'")
        return
    
    test_image_path = test_image_paths[0]
    img_bgr = cv2.imread(test_image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    _, detections_with_uncertainty = get_predictions_with_confidence(BEST_MODEL_PATH, img_rgb)
    
    demo_img = img_bgr.copy()
    names = model.names
    
    for det in detections_with_uncertainty:
        x1, y1, x2, y2, conf, cls, cls_unc, loc_unc = det.cpu().numpy()
        
        # --- THIS IS THE FINAL FIX ---
        norm_unc = min(float(loc_unc) / 0.5, 1.0) # Ensure loc_unc is float
        color = (0, int(255 * (1 - norm_unc)), int(255 * norm_unc)) # Cast to int for OpenCV
        # --- END OF FIX ---

        cv2.rectangle(demo_img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"{names[int(cls)]} {conf:.2f} | Unc: {loc_unc:.3f}"
        cv2.putText(demo_img, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(DEMO_OUTPUT_PATH, demo_img)
    print(f"✅ Demo image saved to '{DEMO_OUTPUT_PATH}'")

    try:
        plt.figure(figsize=(12, 12))
        plt.imshow(cv2.cvtColor(demo_img, cv2.COLOR_BGR2RGB))
        plt.title("Detection Demo with Confidence (Red = Less Confident)")
        plt.axis('off')
        plt.show()
    except Exception as e:
        print(f"Could not display plot (this is normal in some environments). Image was saved to disk. Error: {e}")

# =============================================================================
# ## Main Execution Block
# =============================================================================
if __name__ == '__main__':
    if run_ssl:
        run_ssl_training()
    
    if run_finetune:
        run_finetuning()
        
    if run_demo:
        run_evaluation_and_demo()
        
    print("\n🎉 All selected steps completed! 🎉")