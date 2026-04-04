import numpy as np
from PIL import Image
from enum import Enum
import torch
import torch.nn as nn
from torchvision import models, transforms
import torchvision.transforms.functional as TF


class ImageType(Enum):
    BODY = "BODY"
    EYE = "EYE"
    GILL = "GILL"
    UNKNOWN = "UNKNOWN"
    NOT_A_FISH = "NOT_A_FISH"


# Fish-related class indices in the ImageNet-1K label set
FISH_CLASS_INDICES = {
    0,   # tench
    1,   # goldfish
    2,   # great white shark
    3,   # tiger shark
    4,   # hammerhead shark
    5,   # electric ray
    6,   # stingray
    389, # barracouta
    390, # eel
    391, # coho salmon
    392, # rock beauty
    393, # anemone fish
    394, # sturgeon
    395, # gar
    396, # lionfish
    397, # puffer fish
}

# ImageNet normalization & resize for the ImageNet-pretrained gate model.
# NOTE: We deliberately avoid transforms.ToTensor() because it calls
# torch.from_numpy() which crashes when NumPy's C-API is broken by a
# version mismatch (e.g. NumPy 2.x installed alongside torch built for 1.x).
# TF.pil_to_tensor reads PIL's internal buffer directly — no NumPy needed.
_gate_resize = transforms.Resize((224, 224))
_gate_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

def _pil_to_tensor_safe(img: Image.Image) -> torch.Tensor:
    """Convert PIL image to float tensor [0,1] without touching NumPy."""
    img = _gate_resize(img)
    t = TF.pil_to_tensor(img)          # uint8 [C,H,W], no numpy
    t = t.float() / 255.0              # scale to [0,1]
    return _gate_normalize(t)

_gate_model = None

def _get_gate_model():
    global _gate_model
    if _gate_model is None:
        print("   [Router] Loading ImageNet fish gate (MobileNetV2)...")
        # Fresh MobileNetV2 with original 1000-class ImageNet head
        _gate_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        _gate_model.eval()
    return _gate_model


def is_valid_fish_image(image: Image.Image) -> tuple[bool, float]:
    """
    Uses a pre-trained ImageNet MobileNetV2 to check if top-K predictions
    fall within known fish class indices. Reliable, offline, no text prompts.
    Returns (is_fish, top_score).
    """
    model = _get_gate_model()
    tensor = _pil_to_tensor_safe(image).unsqueeze(0)
    
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    # Check top 5 predictions for any fish class
    top5_probs, top5_indices = torch.topk(probs, 5)
    
    for idx, prob in zip(top5_indices.tolist(), top5_probs.tolist()):
        if idx in FISH_CLASS_INDICES:
            return True, prob
    
    # Return the highest score seen among fish classes (even if they didn't make top 5)
    fish_score = max(probs[i].item() for i in FISH_CLASS_INDICES)
    return False, fish_score



def _has_red_dominance(image: Image.Image) -> tuple[bool, float]:
    """
    Detects gill-red using HSV color space, which is robust to lighting changes.
    Gills are reliably in the red hue range (0-15 or 340-360 degrees in HSV).
    Returns (is_dominant, red_ratio).
    """
    hsv = image.convert('HSV')
    # Use torch tensor conversion instead of np.array to avoid NumPy C-API issues
    hsv_array = TF.pil_to_tensor(hsv).permute(1, 2, 0).float().numpy()

    h, s, v = hsv_array[:, :, 0], hsv_array[:, :, 1], hsv_array[:, :, 2]

    # PIL HSV: H is 0-255 (not 0-360). Red wraps around 0 and 255.
    # Red hue range: 0-15 degrees -> 0-10 in PIL scale, and 340-360 -> 240-255 in PIL scale
    red_hue_low  = (h <= 10)
    red_hue_high = (h >= 240)
    has_saturation = s > 80   # Must be a vivid red, not washed out grey/pink
    has_brightness = v > 80   # Must be visible, not black

    red_mask = (red_hue_low | red_hue_high) & has_saturation & has_brightness
    red_ratio = red_mask.sum() / red_mask.size
    return red_ratio > 0.06, red_ratio


def _has_dark_circular_region(img_array: np.ndarray) -> tuple[bool, float]:
    """
    Checks for a distinct dark circular pupil-like region surrounded by a lighter iris.
    Uses a sliding window to robustly detect both centered and off-center eyes.
    Returns (has_eye_structure, score).
    """
    gray = np.mean(img_array, axis=2)
    h, w = gray.shape

    # Sample box size to simulate a pupil (approx 20% of image dimension)
    box_s = min(h, w) // 5
    step = box_s // 2
    
    best_contrast = 0.0

    for y in range(0, h - box_s + 1, step):
        for x in range(0, w - box_s + 1, step):
            center_crop = gray[y:y+box_s, x:x+box_s]
            center_mean = center_crop.mean()
            
            # The pupil must be reasonably dark (less than 120 out of 255)
            # If it's too bright, it's not a black pupil
            if center_mean > 120:
                continue
                
            # Define surrounding ring (twice the box size)
            ry1 = max(0, y - box_s)
            ry2 = min(h, y + 2*box_s)
            rx1 = max(0, x - box_s)
            rx2 = min(w, x + 2*box_s)
            
            surround_area = gray[ry1:ry2, rx1:rx2]
            
            # Compute sum and count of the surrounding ring specifically
            surround_sum = surround_area.sum() - center_crop.sum()
            surround_count = surround_area.size - center_crop.size
            
            if surround_count > 0:
                surround_mean = surround_sum / surround_count
                contrast = surround_mean - center_mean
                if contrast > best_contrast:
                    best_contrast = contrast

    # An eye closeup typically has a very stark contrast between pupil and iris (>35)
    return best_contrast > 35, float(best_contrast)



def classify_image_type(image: Image.Image) -> ImageType:
    """
    Full router: first validates the image is a fish, then routes to BODY, EYE, or GILL.
    """
    # --- Step 0: Fish Validity Gate ---
    is_fish, gate_score = is_valid_fish_image(image)
    print(f"   [Router Trace] Fish gate: {'PASS' if is_fish else 'FAIL'} (Score: {gate_score:.2%})")
    
    if not is_fish:
        return ImageType.NOT_A_FISH
    
    # Resize to a standard working size for consistent analysis
    img = image.copy()
    img.thumbnail((512, 512))
    img_array = TF.pil_to_tensor(img).permute(1, 2, 0).float().numpy()

    # --- Step 1: Check for Gill (Red Color Dominance) ---
    is_gill, red_ratio = _has_red_dominance(img)
    print(f"   [Router Trace] HSV red ratio: {red_ratio:.2%} | Is Gill: {is_gill}")

    if is_gill:
        return ImageType.GILL

    # --- Step 2: Check for Eye (Dark Circular Center vs Lighter Surround) ---
    has_eye, contrast_score = _has_dark_circular_region(img_array)
    print(f"   [Router Trace] Center-surround contrast: {contrast_score:.1f} | Has Eye: {has_eye}")

    if has_eye:
        return ImageType.EYE

    # --- Step 3: Default to Body ---
    return ImageType.BODY
