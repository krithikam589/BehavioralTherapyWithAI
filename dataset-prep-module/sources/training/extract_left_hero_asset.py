import cv2
import numpy as np
import os

def extract_left_hero_asset(image_path, output_path, target_size=1024, padding=80):
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not read image.")
        return

    height, width = img.shape[:2]

    # 1. Geometrically slice the left 45% of the image
    # This guarantees we only look at the hero and ignore the small grid on the right
    left_boundary = int(width * 0.45)
    left_region = img[:, :left_boundary]

    # 2. Threshold the left region to find all non-white pixels
    gray = cv2.cvtColor(left_region, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    # 3. Find all coordinates of the non-white pixels (ignores contour breaks)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        print("Error: No character pixels found in the left region.")
        return

    # 4. Get the absolute bounding box containing ALL character pixels in that region
    x, y, w, h = cv2.boundingRect(coords)

    # Extract the complete character ROI from the left region
    character_roi = left_region[y:y+h, x:x+w]

    # 5. Pad into a perfect square canvas
    side_length = max(w, h) + padding
    square_canvas = np.ones((side_length, side_length, 3), dtype=np.uint8) * 255

    start_y = (side_length - h) // 2
    start_x = (side_length - w) // 2

    square_canvas[start_y:start_y+h, start_x:start_x+w] = character_roi

    # 6. Upscale to high-resolution master asset
    final_image = cv2.resize(square_canvas, (target_size, target_size), interpolation=cv2.INTER_CUBIC)

    cv2.imwrite(output_path, final_image)
    print(f"Successfully saved complete left-side hero asset to: {os.path.abspath(output_path)}")

# Execution
extract_left_hero_asset('../../images/input/curated/girl-1.png', 'images/output/heroine_girl_1_base.png')