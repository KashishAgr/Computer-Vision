import torch
import torch.nn.functional as F
import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import SegformerForSemanticSegmentation

# ============== 1. SETUP AND CONFIGURATION ==============
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# --- ❗️ IMPORTANT: This MUST be the path to the FOLDER ---
MODEL_FOLDER_PATH = "/content/drive/MyDrive/CV_Project/segFormer" 

# --- Path to your test image ---
TEST_IMAGE_PATH = "/content/validation1.png"

# --- Define your classes and color palette ---
classes = ['background', 'beam', 'board', 'bookcase', 'ceiling', 'chair', 'clutter',
           'column', 'door', 'floor', 'sofa', 'table', 'wall', 'window']
palette = [[0,0,0], [216,86,98], [217,129,89], [148,108,9], [196,217,81],
           [71,154,24], [7,54,24], [91,114,29], [93,199,167], [52,121,177],
           [52,12,77], [154,81,170], [194,86,190], [94,86,90]]
palette_np = np.array(palette, dtype=np.uint8)


# ============== 2. LOAD THE TRAINED SEGFORMER MODEL ==============
print(f"Loading model from folder: {MODEL_FOLDER_PATH}...")

# This command reads config.json to build the right model, then loads model.safetensors
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_FOLDER_PATH).to(DEVICE)
model.eval()
print("✅ Model loaded successfully!")


# ============== 3. PREPARE THE IMAGE AND PREDICT ==============
# Get image dimensions from the model's config for consistency
IMG_HEIGHT = 384
IMG_WIDTH = 768

transform = A.Compose([
    A.Resize(height=IMG_HEIGHT, width=IMG_WIDTH),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

image = cv2.imread(str(TEST_IMAGE_PATH))
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
original_height, original_width, _ = image_rgb.shape

augmented = transform(image=image_rgb)
input_tensor = augmented['image'].unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(pixel_values=input_tensor)
    logits = outputs.logits

upsampled_logits = F.interpolate(logits, size=(IMG_HEIGHT, IMG_WIDTH), mode="bilinear", align_corners=False)
pred_mask = torch.argmax(upsampled_logits, dim=1).squeeze(0).cpu().numpy()
pred_mask_resized = cv2.resize(
    pred_mask.astype(np.uint8),
    (original_width, original_height),
    interpolation=cv2.INTER_NEAREST
)
colorized_mask = palette_np[pred_mask_resized]
blended_image = cv2.addWeighted(image_rgb, 0.6, colorized_mask, 0.4, 0.0)


# ============== 4. VISUALIZE THE RESULTS ==============
print("Displaying results...")

fig, ax = plt.subplots(1, 3, figsize=(24, 12))
# ... (visualization code is the same) ...
ax[0].imshow(image_rgb)
ax[0].set_title("Original Test Image", fontsize=16)
ax[0].axis('off')
ax[1].imshow(colorized_mask)
ax[1].set_title("Predicted Semantic Mask", fontsize=16)
ax[1].axis('off')
ax[2].imshow(blended_image)
ax[2].set_title("Blended Output (60% Img, 40% Mask)", fontsize=16)
ax[2].axis('off')
patches = [mpatches.Patch(color=np.array(color)/255., label=label) for label, color in zip(classes, palette)]
fig.legend(handles=patches, loc='lower center', ncol=7, fontsize='large', bbox_to_anchor=(0.5, 0.05))
plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.show()