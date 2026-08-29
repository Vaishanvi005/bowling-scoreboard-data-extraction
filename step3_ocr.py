import cv2
import os
import re
import json
import pandas as pd
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from pytesseract import Output

INPUT_IMAGE = "output/ocr_ready/05_contrast_enhanced.jpg"
OUTPUT_DIR = "output/extracted_data"


def clean_text(text):
    text = text.strip()
    text = text.replace("—", "-").replace("–", "-")
    return text


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image = cv2.imread(INPUT_IMAGE)
    if image is None:
        raise FileNotFoundError(
            f"Could not open {INPUT_IMAGE}. Run Step 2 first."
        )

    print("=" * 60)
    print("BOWLING SCOREBOARD - STEP 3: OCR EXTRACTION")
    print("=" * 60)
    print(f"Input: {INPUT_IMAGE}")
    print("Running Tesseract OCR...")

    # Sparse-text mode works better for the separate cells of the scoreboard.
    config = "--oem 3 --psm 11"
    raw_text = pytesseract.image_to_string(image, config=config)

    # Get every OCR word with its confidence and bounding box.
    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=Output.DATAFRAME
    )
    data = data.dropna(subset=["text"])
    data["text"] = data["text"].astype(str).map(clean_text)
    data = data[data["text"].str.len() > 0]
    data["conf"] = pd.to_numeric(data["conf"], errors="coerce")
    data = data[data["conf"] >= 0]

    words = data[
        ["text", "conf", "left", "top", "width", "height"]
    ].copy()
    words.to_csv(
        os.path.join(OUTPUT_DIR, "ocr_words.csv"),
        index=False
    )

    # Extract useful score-like tokens. Bowling symbols may be X, /, -, or digits.
    score_pattern = re.compile(r"^[0-9Xx/\-]+$")
    score_tokens = []
    for _, row in words.iterrows():
        token = str(row["text"]).strip()
        if score_pattern.match(token):
            score_tokens.append({
                "token": token.upper(),
                "confidence": round(float(row["conf"]), 2),
                "x": int(row["left"]),
                "y": int(row["top"])
            })

    # Detect likely alphabetic names/labels.
    text_tokens = []
    for _, row in words.iterrows():
        token = str(row["text"]).strip()
        if re.search(r"[A-Za-z]", token) and not score_pattern.match(token):
            text_tokens.append({
                "token": token,
                "confidence": round(float(row["conf"]), 2),
                "x": int(row["left"]),
                "y": int(row["top"])
            })

    result = {
        "source_image": INPUT_IMAGE,
        "ocr_mode": "Tesseract OEM 3, PSM 11",
        "raw_ocr_text": raw_text.strip(),
        "detected_text_tokens": text_tokens,
        "detected_score_tokens": score_tokens,
        "note": (
            "This is the first OCR extraction stage. "
            "Tokens are preserved with coordinates and confidence so that "
            "the next stage can map them to exact players and bowling frames."
        )
    }

    with open(
        os.path.join(OUTPUT_DIR, "extracted_scoreboard.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    with open(
        os.path.join(OUTPUT_DIR, "raw_ocr.txt"),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(raw_text)

    # Draw OCR boxes for documentation/demo.
    annotated = image.copy()
    for _, row in words.iterrows():
        x = int(row["left"])
        y = int(row["top"])
        w = int(row["width"])
        h = int(row["height"])
        text = str(row["text"])
        conf = float(row["conf"])

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"{text} ({conf:.0f})",
            (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "ocr_detected_text.jpg"),
        annotated
    )

    print(f"OCR words extracted: {len(words)}")
    print(f"Score-like tokens extracted: {len(score_tokens)}")
    print(f"Text/name-like tokens extracted: {len(text_tokens)}")
    print("-" * 60)
    print("Created:")
    print("  raw_ocr.txt")
    print("  ocr_words.csv")
    print("  extracted_scoreboard.json")
    print("  ocr_detected_text.jpg")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()