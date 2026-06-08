import cv2
import numpy as np
import torch
from collections import deque
from ultralytics import YOLO

# =====================================================================
# Configuration Parameters
# =====================================================================
MODEL_NAME = "yolov8n-seg.pt"  # Nano segmentation model for maximum real-time performance
TILE_SIZE = 4                 # Grid tile dimensions (4x4 pixels)
MASK_DILATE_SIZE = 7        # Kernel size to dilate human mask (covers body edges & shadows)
MASK_HISTORY_LEN = 1          # Number of frames to union mask history (handles model dropouts)
INFERENCE_SIZE = 320          # YOLO model input size (320 gives 2-3x higher FPS than 640)
LEARNING_RATE = 0.02          # Background running average alpha (slow, stable background updates)
DIFF_THRESHOLD = 20           # Consensus threshold in pixels (trust updates below this difference)

# =====================================================================
# Initialization
# =====================================================================
# Detect hardware acceleration (CUDA/GPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Initializing YOLOv8 segmentation model ({MODEL_NAME}) on: {device.upper()}")
model = YOLO(MODEL_NAME)
if device == "cuda":
    model.to("cuda")

# Initialize default webcam
print("Opening webcam video stream...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit()

# Capture initial frame to dynamically set grid dimensions
ret, frame = cap.read()
if not ret:
    print("Error: Could not retrieve initial frame from webcam.")
    cap.release()
    exit()

H_orig, W_orig, C = frame.shape
print(f"Webcam original resolution: {W_orig}x{H_orig}")

# Crop dimensions to make them perfectly divisible by TILE_SIZE
H = (H_orig // TILE_SIZE) * TILE_SIZE
W = (W_orig // TILE_SIZE) * TILE_SIZE
rows = H // TILE_SIZE
cols = W // TILE_SIZE
print(f"Cropped processing resolution: {W}x{H}")
print(f"Grid setup: {cols}x{rows} tiles of size {TILE_SIZE}x{TILE_SIZE}")

# Precompute tile boundary coordinates for optimized runtime lookup
tile_slices = []
for r in range(rows):
    y1 = r * TILE_SIZE
    y2 = min((r + 1) * TILE_SIZE, H)
    row_slices = []
    for c in range(cols):
        x1 = c * TILE_SIZE
        x2 = min((c + 1) * TILE_SIZE, W)
        row_slices.append((y1, y2, x1, x2))
    tile_slices.append(row_slices)

# Initial cropped frame tiles (converted to float32 for floating-point calculations)
frame_cropped = frame[:H, :W]
first_frame_tiles = frame_cropped.reshape(rows, TILE_SIZE, cols, TILE_SIZE, 3).transpose(0, 2, 1, 3, 4).copy().astype(np.float32)

# Background statistics
# 1. Background Mean: Holds the learned background pixels
background_mean = first_frame_tiles.copy()
# 2. Background Variance: Track noise level to perform statistical consensus checks
background_variance = np.full_like(background_mean, 100.0)

# 3. Age-Based Confidence Map: Tracks clean frames count per tile (starts at 100 for immediate output)
tile_confidence = np.full((rows, cols), 100.0, dtype=np.float32)

# Deque to maintain the recent history of human masks to prevent dropout leakage
mask_history = deque(maxlen=MASK_HISTORY_LEN)

# Visual toggle
show_grid = False

print("\n=======================================================")
print("System Running. Controls:")
print("  Press 'r' to reset the background memory to current frame.")
print("  Press 'g' to toggle the grid tile overlay visualization.")
print("  Press 'ESC' to terminate the program.")
print("=======================================================\n")

# =====================================================================
# Main Real-Time Processing Loop
# =====================================================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab next frame.")
        break

    frame_cropped = frame[:H, :W]

    # 1. Human Detection & Segmentation Mask Generation
    results = model(frame_cropped, imgsz=INFERENCE_SIZE, verbose=False, device=device)
    
    current_mask = np.zeros((H, W), dtype=np.uint8)
    person_detected = False

    for result in results:
        if result.masks is not None:
            # Map masks back to original frame size
            for mask_coords, box in zip(result.masks.xy, result.boxes):
                class_id = int(box.cls[0])
                if class_id == 0:  # Class 0 is 'person' in COCO
                    person_detected = True
                    if len(mask_coords) > 0:
                        polygon = mask_coords.astype(np.int32)
                        cv2.fillPoly(current_mask, [polygon], 255)

    # 2. Post-processing: Dilate the mask to account for edge boundaries and shadows
    if person_detected and MASK_DILATE_SIZE > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASK_DILATE_SIZE, MASK_DILATE_SIZE))
        current_mask = cv2.dilate(current_mask, kernel, iterations=1)

    # 3. Temporal Smoothing: Union current mask with historical masks
    mask_history.append(current_mask.copy())
    
    combined_mask = np.zeros((H, W), dtype=np.uint8)
    for hist_mask in mask_history:
        combined_mask = cv2.bitwise_or(combined_mask, hist_mask)

    # Reshape frame and mask into tile grids
    frame_tiles = frame_cropped.reshape(rows, TILE_SIZE, cols, TILE_SIZE, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
    mask_tiles = combined_mask.reshape(rows, TILE_SIZE, cols, TILE_SIZE).transpose(0, 2, 1, 3)

    # Calculate human pixel occupancy in each tile
    human_pixel_counts = np.count_nonzero(mask_tiles, axis=(2, 3))
    clean_mask = (human_pixel_counts == 0)
    occupied_mask = ~clean_mask

    # 4. Age-Based Confidence Map Update
    # Clean tiles increase confidence slowly (+1.0)
    # Occupied tiles decay confidence instantly (-10.0) to prevent ghosting/bleeding
    tile_confidence[clean_mask] = np.minimum(tile_confidence[clean_mask] + 1.0, 100.0)
    tile_confidence[occupied_mask] = np.maximum(tile_confidence[occupied_mask] - 10.0, 0.0)

    # 5. Background Model Update (Running Mean & Variance with Consensus Filter)
    stable_clean_mask = clean_mask & (tile_confidence > 30.0)
    
    if np.any(stable_clean_mask):
        # Consensus Voting: Check if current observation fits background model statistics
        diff = np.abs(frame_tiles[stable_clean_mask] - background_mean[stable_clean_mask])
        std = np.sqrt(background_variance[stable_clean_mask])
        
        mean_diff = np.mean(diff, axis=(1, 2, 3))
        mean_std = np.mean(std, axis=(1, 2, 3))
        
        # Trusted if difference is within 3 standard deviations (or minimum threshold of 20)
        is_trusted = (mean_diff < np.maximum(3.0 * mean_std, DIFF_THRESHOLD))
        
        # Stale Background / Moved Object Detection:
        # If the tile has been clean for a long time (confidence >= 90) but shows a large difference,
        # we assume it is a stale background (e.g. removed object or permanent lighting change).
        # We force an instant overwrite to reset the background to the current scene.
        is_stale = (~is_trusted) & (tile_confidence[stable_clean_mask] >= 90.0)
        
        # Apply running average blending on normal trusted updates
        if np.any(is_trusted):
            trusted_mask = stable_clean_mask.copy()
            trusted_mask[stable_clean_mask] = is_trusted
            
            delta = frame_tiles[trusted_mask] - background_mean[trusted_mask]
            background_mean[trusted_mask] += LEARNING_RATE * delta
            background_variance[trusted_mask] += LEARNING_RATE * (delta**2 - background_variance[trusted_mask])
            
        # Apply instant reset for stale background regions
        if np.any(is_stale):
            stale_mask = stable_clean_mask.copy()
            stale_mask[stable_clean_mask] = is_stale
            
            background_mean[stale_mask] = frame_tiles[stale_mask]
            background_variance[stale_mask] = 100.0  # Reset variance

    # Reconstruct the background frame from the tile-based background mean
    memory_frame = np.clip(
        background_mean.transpose(0, 2, 1, 3, 4).reshape(H, W, 3),
        0, 255
    ).astype(np.uint8)

    # 6. Mask Feathering & Image Reconstruction
    # Apply Gaussian blur to the combined mask to soften the edges (removes cutout artifacts)
    feather_kernel_size = 21
    if feather_kernel_size % 2 == 0:
        feather_kernel_size += 1
    feathered_mask = cv2.GaussianBlur(combined_mask, (feather_kernel_size, feather_kernel_size), 0)
    
    mask_float = feathered_mask.astype(np.float32) / 255.0
    mask_float_3d = np.expand_dims(mask_float, axis=2)

    # Blend original frame and background memory frame using the feathered mask
    reconstructed_display = (
        frame_cropped.astype(np.float32) * (1.0 - mask_float_3d) +
        memory_frame.astype(np.float32) * mask_float_3d
    ).astype(np.uint8)

    # Smooth the final output to minimize pixel variations
    reconstructed_display = cv2.GaussianBlur(reconstructed_display, (5, 5), 0)

    # 7. Grid Visualization Overlay (drawn on a copy so we don't pollute background memory)
    if show_grid:
        overlay = reconstructed_display.copy()
        # Horizontal lines
        for r in range(1, rows):
            y = r * TILE_SIZE
            cv2.line(overlay, (0, y), (W, y), (0, 255, 0), 1)
        # Vertical lines
        for c in range(1, cols):
            x = c * TILE_SIZE
            cv2.line(overlay, (x, 0), (x, H), (0, 255, 0), 1)
        reconstructed_display = overlay

    # 8. UI Rendering: Display final reconstructed output
    cv2.imshow("Reconstructed (Human-Erased)", reconstructed_display)

    # 9. Keyboard Input Events
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        break
    elif key == ord('r'):
        first_frame_tiles = frame_cropped.reshape(rows, TILE_SIZE, cols, TILE_SIZE, 3).transpose(0, 2, 1, 3, 4).copy().astype(np.float32)
        background_mean = first_frame_tiles.copy()
        background_variance.fill(100.0)
        tile_confidence.fill(100.0)
        mask_history.clear()
        print("Background statistics and confidence reset.")
    elif key == ord('g'):
        show_grid = not show_grid
        print(f"Grid overlay visualization toggled: {'ON' if show_grid else 'OFF'}")

# Clean up resources
cap.release()
cv2.destroyAllWindows()
print("Webcam stream closed safely.")