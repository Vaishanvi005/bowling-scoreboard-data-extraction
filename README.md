# Bowling Scoreboard Data Extraction

## Step 1 - Scoreboard Detection

This project processes the provided `bowling_scoreboard.mp4` video and detects frames containing the bowling scoreboard.

### Current pipeline

`Video -> Sample frames -> Detect scoreboard frames -> Draw detection box -> Save detected frames`

### Setup

1. Create and activate a Python virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Put the provided video here:

```text
input/bowling_scoreboard.mp4
```

4. Run:

```bash
python main.py
```

### Output

Detected scoreboard frames are saved in:

```text
output/detected_frames/
```

Each saved image contains a green bounding box and the label `SCOREBOARD DETECTED`.

## Next steps

- Crop the scoreboard region
- Preprocess the image
- Apply OCR
- Extract player names, frame scores, and totals
- Export structured data to CSV/JSON

## Step 2 - Scoreboard Cropping and OCR Preprocessing

Step 2 automatically selects the sharpest frame detected in Step 1, crops the scoreboard region, and creates several OCR-ready versions.

Pipeline:

`Detected scoreboard frame -> Crop ROI -> Upscale -> Grayscale -> Contrast enhancement -> Adaptive threshold`

Run:

```bash
python step2_preprocess.py
```

Output:

```text
output/ocr_ready/
├── 01_selected_frame.jpg
├── 02_scoreboard_crop.jpg
├── 03_upscaled.jpg
├── 04_grayscale.jpg
├── 05_contrast_enhanced.jpg
└── 06_ocr_binary.jpg
```

These processed images will be used in Step 3 for OCR and structured scoreboard data extraction.


## Step 3 - OCR Text and Score Extraction

Step 3 runs Tesseract OCR on the enhanced scoreboard image and saves:

- `raw_ocr.txt` — raw OCR text
- `ocr_words.csv` — each detected word with confidence and coordinates
- `extracted_scoreboard.json` — text and score-like tokens in structured JSON
- `ocr_detected_text.jpg` — scoreboard image with OCR bounding boxes

Run:

```bash
python step3_ocr.py
```

The OCR coordinates are intentionally preserved. In the next step, the detected tokens can be mapped to the exact scoreboard rows and frame columns to produce the final player/frame table.


## Step 4 - Structured Scoreboard Data

Step 4 maps the extracted scoreboard information into a structured table.

Pipeline:

`Player row + Frame column -> Bowling notation -> Total -> CSV/JSON`

Run:

```bash
python step4_structure.py
```

Final outputs:

```text
output/final_scoreboard/
├── final_scoreboard.csv
├── final_scoreboard.json
├── final_output.txt
├── validation_report.csv
└── grid_mapping.jpg
```

The final CSV and JSON are the primary extracted-data outputs for submission.
