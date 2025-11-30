import torch
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ============== 1. SETUP AND CONFIGURATION ==============
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

IMG_HEIGHT = 256
IMG_WIDTH = 512
NUM_CLASSES = 14

MODEL_PATH = Path("/content/drive/MyDrive/CV_Project/best_model_weighted_resumed_3.pth")
TEST_IMAGE_PATH = Path("/content/5.jpg")

classes = ['background', 'beam', 'board', 'bookcase', 'ceiling', 'chair', 'clutter',
           'column', 'door', 'floor', 'sofa', 'table', 'wall', 'window']

palette = [[0,0,0], [216,86,98], [217,129,89], [148,108,9], [196,217,81],
           [71,154,24], [7,54,24], [91,114,29], [93,199,167], [52,121,177],
           [52,12,77], [154,81,170], [194,86,190], [94,86,90]]
palette_np = np.array(palette, dtype=np.uint8)


# ============== 2. LOAD THE TRAINED MODEL ==============

model = smp.DeepLabV3Plus(
    encoder_name="resnet50",
    encoder_weights=None,
    in_channels=3,
    classes=NUM_CLASSES,
)

# --- ✨ CORRECTED LOADING LOGIC ---
# Load the entire checkpoint dictionary, allowing all objects
print("Loading checkpoint...")
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

# Extract and load only the model's weights from the dictionary
model.load_state_dict(checkpoint['model_state_dict'])
# ---------------------------------

model.to(DEVICE)
model.eval()

print(f"✅ Model loaded successfully from {MODEL_PATH}")


# ============== 3. PREPARE THE IMAGE AND PREDICT ==============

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
    logits = model(input_tensor)

pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

pred_mask_resized = cv2.resize(
    pred_mask.astype(np.uint8),
    (original_width, original_height),
    interpolation=cv2.INTER_NEAREST
)

colorized_mask = palette_np[pred_mask_resized]

# Create the blended image
alpha = 0.6 # Weight for the original image
beta = 0.4  # Weight for the mask
blended_image = cv2.addWeighted(image_rgb, alpha, colorized_mask, beta, 0.0)


# ============== 4. VISUALIZE THE RESULTS ==============
print("Displaying results...")

fig, ax = plt.subplots(1, 3, figsize=(24, 12))

ax[0].imshow(image_rgb)
ax[0].set_title("Original Test Image", fontsize=16)
ax[0].axis('off')

ax[1].imshow(colorized_mask)
ax[1].set_title("Predicted Semantic Mask", fontsize=16)
ax[1].axis('off')

ax[2].imshow(blended_image)
ax[2].set_title("Blended Output (60% Img, 40% Mask)", fontsize=16)
ax[2].axis('off')

patches = [mpatches.Patch(color=np.array(color)/255., label=label)
           for label, color in zip(classes, palette)]

fig.legend(handles=patches,
           loc='lower center',
           ncol=7,
           fontsize='large',
           bbox_to_anchor=(0.5, 0.05))

plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.show()