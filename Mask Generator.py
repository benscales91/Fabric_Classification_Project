import os
import cv2
import numpy as np
from math import degrees, atan2, cos, sin, pi


def generate_grain_mask_fft(image_path, mask_output_dir):
    """
    Analyzes a fabric image using FFT to find the dominant weave angle,
    then draws a mask at that angle.
    """

    # 1. Load and Preprocess Image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return

    # Resize to a common size if needed (optional, but good practice)
    img = cv2.resize(img, (256, 256))
    rows, cols = img.shape
    center_r, center_c = rows // 2, cols // 2

    # 2. Perform 2D Fast Fourier Transform (FFT)
    # The image is padded for better performance
    dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    # Compute the magnitude spectrum (log magnitude for visibility)
    magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]) + 1e-10)

    # 3. Find the Dominant Frequency Spot
    # We blur the spectrum to make the detection more stable
    # We ignore the very center (DC component)
    mask = np.zeros(magnitude_spectrum.shape, dtype=np.uint8)
    cv2.circle(mask, (center_c, center_r), radius=20, color=0, thickness=-1)  # Black out center

    blurred_spectrum = cv2.blur(magnitude_spectrum.astype(np.float32), (15, 15))

    # Find the location of the brightest spot (the dominant frequency)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred_spectrum, mask=mask)

    # The brightest spot location
    spot_c, spot_r = max_loc

    # 4. Calculate the Angle of the Grain Line
    # Calculate angle from the center of the spectrum to the brightest spot
    dx = spot_c - center_c
    dy = spot_r - center_r

    # Angle in radians, then convert to degrees, adjust for 0-180 range
    angle_rad = atan2(dy, dx)
    angle_deg = degrees(angle_rad)

    # Normalize angle to the range [0, 180) for a grain line
    if angle_deg < 0:
        angle_deg += 180
    if angle_deg >= 180:
        angle_deg -= 180

    # We will use the angle_rad here to draw the line

    # 5. Draw the Mask Image
    mask_img = np.zeros((rows, cols), dtype=np.uint8)

    # Define line properties
    line_length = rows // 2

    # Calculate line end points based on the angle (centered on the image)
    x1 = int(center_c - line_length * cos(angle_rad))
    y1 = int(center_r - line_length * sin(angle_rad))
    x2 = int(center_c + line_length * cos(angle_rad))
    y2 = int(center_r + line_length * sin(angle_rad))

    # Draw the white line on the black mask
    cv2.line(mask_img, (x1, y1), (x2, y2), 255, thickness=2)

    # 6. Save the Mask
    image_filename = os.path.basename(image_path)
    mask_filename = image_filename.replace('.png', '_mask.png')  # Naming convention for U-Net

    os.makedirs(mask_output_dir, exist_ok=True)
    mask_output_path = os.path.join(mask_output_dir, mask_filename)
    cv2.imwrite(mask_output_path, mask_img)

    print(f"Processed: {image_filename}, Angle: {angle_deg:.2f}°, Mask saved to {mask_output_path}")


# --- 3. EXECUTION ---
import glob # Ensure this is imported at the top of your file

ORIGINAL_IMAGES_DIR = r'C:\Users\Ben\OneDrive\Data Science\Textiles Project\TFD_Reorganized_Dataset'
MASK_OUTPUT_DIR = r'C:\Users\Ben\OneDrive\Data Science\Textiles Project\train_masks'

for filename in os.listdir(ORIGINAL_IMAGES_DIR):
    if filename.endswith(".png"):
        image_path = os.path.join(ORIGINAL_IMAGES_DIR, filename)
        generate_grain_mask_fft(image_path, MASK_OUTPUT_DIR)

# ... (Definitions of ORIGINAL_IMAGES_DIR and MASK_OUTPUT_DIR remain the same) ...

# Find ALL .png files in the ORIGINAL_IMAGES_DIR and all its subdirectories (001, 002, etc.)
all_image_paths = glob.glob(os.path.join(ORIGINAL_IMAGES_DIR, '**', '*.png'), recursive=True)

if not all_image_paths:
    print("-" * 50)
    print(f"ERROR: No images found to process in: {ORIGINAL_IMAGES_DIR}")
    print("Check if subfolders (001, 002, etc.) contain .png files.")
    print("-" * 50)
    exit()

print(f"Found {len(all_image_paths)} images. Starting mask generation...")
for image_path in all_image_paths:
    generate_grain_mask_fft(image_path, MASK_OUTPUT_DIR)

print("Finished mask generation.")