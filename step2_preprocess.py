import cv2
import os
import numpy as np

INPUT_DIR = "output/detected_frames"
OUTPUT_DIR = "output/ocr_ready"

# ROI chosen from the actual bowling video after inspecting detected frames.
# It keeps the scoreboard while removing most of the surrounding game screen.
ROI = (20, 20, 820, 340)  # x, y, width, height


def sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def preprocess_for_ocr(scoreboard):
    # 1. Upscale: small characters become easier for OCR to read.
    enlarged = cv2.resize(
        scoreboard, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
    )

    # 2. Convert to grayscale.
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

    # 3. Improve local contrast.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 4. Light denoising while preserving character edges.
    denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # 5. Adaptive threshold gives OCR a clean high-contrast version.
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7
    )

    return enlarged, gray, enhanced, binary


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = sorted(
        [
            os.path.join(INPUT_DIR, f)
            for f in os.listdir(INPUT_DIR)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
    )

    if not files:
        raise FileNotFoundError(
            "No detected scoreboard frames found. Run Step 1 first."
        )

    # Pick the sharpest detected frame automatically.
    best_file = max(files, key=lambda p: sharpness(cv2.imread(p)))
    frame = cv2.imread(best_file)

    if frame is None:
        raise RuntimeError(f"Could not read {best_file}")

    x, y, w, h = ROI
    scoreboard = frame[y:y+h, x:x+w]

    enlarged, gray, enhanced, binary = preprocess_for_ocr(scoreboard)

    cv2.imwrite(os.path.join(OUTPUT_DIR, "01_selected_frame.jpg"), frame)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "02_scoreboard_crop.jpg"), scoreboard)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "03_upscaled.jpg"), enlarged)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "04_grayscale.jpg"), gray)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "05_contrast_enhanced.jpg"), enhanced)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "06_ocr_binary.jpg"), binary)

    print("=" * 55)
    print("BOWLING SCOREBOARD - STEP 2: OCR PREPROCESSING")
    print("=" * 55)
    print(f"Selected sharpest frame: {os.path.basename(best_file)}")
    print(f"Scoreboard ROI: x={x}, y={y}, width={w}, height={h}")
    print("Created:")
    print("  01_selected_frame.jpg")
    print("  02_scoreboard_crop.jpg")
    print("  03_upscaled.jpg")
    print("  04_grayscale.jpg")
    print("  05_contrast_enhanced.jpg")
    print("  06_ocr_binary.jpg")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()