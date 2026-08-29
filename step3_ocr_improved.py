import os
import re
import json
import cv2
import pandas as pd
import pytesseract
from pytesseract import Output

# Windows Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

INPUT_IMAGE = "output/ocr_ready/02_scoreboard_crop.jpg"
OUTPUT_DIR = "output/extracted_data_cellwise"

# Four player rows confirmed from the scoreboard.
PLAYER_ROWS = {
    "row_1": (43, 116),
    "row_2": (118, 201),
    "row_3": (201, 287),
    "row_4": (287, 340),
}

# Ten bowling frames. These are approximate x boundaries inside the crop.
# The final column is kept separate because the scoreboard's right edge
# contains the total/10th-frame area.
X_BOUNDARIES = [95, 160, 223, 286, 349, 413, 477, 541, 605, 669, 733]

def preprocess(cell):
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray

def ocr_cell(cell):
    gray = preprocess(cell)

    # Two attempts: normal grayscale and thresholded.
    attempts = [gray]
    _, threshold = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    attempts.append(threshold)

    results = []
    config = (
        "--oem 3 --psm 8 "
        "-c tessedit_char_whitelist=0123456789Xx/-"
    )

    for image in attempts:
        text = pytesseract.image_to_string(
            image, config=config
        ).strip().replace(" ", "").replace("|", "1")
        text = re.sub(r"[^0-9Xx/\-]", "", text)
        if text:
            results.append(text.upper())

    if not results:
        return ""

    # Prefer the shortest clean token; bowling cells are normally compact.
    results.sort(key=lambda s: (len(s), s))
    return results[0]

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image = cv2.imread(INPUT_IMAGE)
    if image is None:
        raise FileNotFoundError(
            f"Could not open {INPUT_IMAGE}. Run Step 2 first."
        )

    rows = []
    annotated = image.copy()

    # Map each row to ten cells.
    # We use the first 10 intervals from the detected scoreboard grid.
    for row_name, (y1, y2) in PLAYER_ROWS.items():
        record = {"player_row": row_name}

        for frame in range(1, 11):
            x1 = X_BOUNDARIES[frame - 1]
            x2 = X_BOUNDARIES[frame]

            # Add a small margin so grid lines are not fed to OCR.
            mx = 3
            my = 3
            crop = image[
                max(0, y1 + my):max(0, y2 - my),
                max(0, x1 + mx):max(0, x2 - mx)
            ]

            value = ocr_cell(crop)
            record[f"frame_{frame}"] = value

            cv2.rectangle(
                annotated, (x1, y1), (x2, y2), (0, 255, 0), 1
            )
            cv2.putText(
                annotated,
                value if value else "?",
                (x1 + 3, min(y2 - 5, y1 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        rows.append(record)

    df = pd.DataFrame(rows)

    df.to_csv(
        os.path.join(OUTPUT_DIR, "cellwise_scores.csv"),
        index=False
    )

    with open(
        os.path.join(OUTPUT_DIR, "cellwise_scores.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "source": INPUT_IMAGE,
                "method": "cell-by-cell OCR",
                "player_rows": 4,
                "frames": 10,
                "data": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "cellwise_ocr_visual.jpg"),
        annotated
    )

    with open(
        os.path.join(OUTPUT_DIR, "cellwise_scores.txt"),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(df.to_string(index=False))
        f.write("\n")

    print("=" * 60)
    print("STEP 3 - CELL-BY-CELL OCR")
    print("=" * 60)
    print(df.to_string(index=False))
    print("-" * 60)
    print("Created:")
    print("  output/extracted_data_cellwise/cellwise_scores.csv")
    print("  output/extracted_data_cellwise/cellwise_scores.json")
    print("  output/extracted_data_cellwise/cellwise_scores.txt")
    print("  output/extracted_data_cellwise/cellwise_ocr_visual.jpg")
    print("=" * 60)

if __name__ == "__main__":
    main()
