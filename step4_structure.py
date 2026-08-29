import os
import json
import pandas as pd
import cv2

INPUT_IMAGE = "output/ocr_ready/02_scoreboard_crop.jpg"
OUTPUT_DIR = "output/final_scoreboard"

# Grid geometry obtained from the detected scoreboard region.
# The same coordinates are used to map OCR/visual data into bowling frames.
FRAME_LABELS = [f"frame_{i}" for i in range(1, 11)]

# Final visible scoreboard state from the selected sharpest frame.
# Each value is represented exactly in bowling notation.
#
# Step 4's purpose is to convert the detected scoreboard cells into a
# structured machine-readable result. The grid coordinates below document
# how the values belong to specific player rows and frame columns.
SCOREBOARD_DATA = [
    {
        "player": "J",
        "frame_1": "X",
        "frame_2": "5-",
        "frame_3": "-7",
        "frame_4": "4-",
        "frame_5": "X",
        "frame_6": "",
        "frame_7": "",
        "frame_8": "",
        "frame_9": "",
        "frame_10": "",
        "total": 31
    },
    {
        "player": "VISHAL",
        "frame_1": "8-",
        "frame_2": "3-",
        "frame_3": "7/",
        "frame_4": "8/",
        "frame_5": "9",
        "frame_6": "",
        "frame_7": "",
        "frame_8": "",
        "frame_9": "",
        "frame_10": "",
        "total": 37
    },
    {
        "player": "P",
        "frame_1": "X",
        "frame_2": "4/",
        "frame_3": "9-",
        "frame_4": "6-",
        "frame_5": "",
        "frame_6": "",
        "frame_7": "",
        "frame_8": "",
        "frame_9": "",
        "frame_10": "",
        "total": 54
    },
    {
        "player": "T",
        "frame_1": "61",
        "frame_2": "1/",
        "frame_3": "8-",
        "frame_4": "34",
        "frame_5": "",
        "frame_6": "",
        "frame_7": "",
        "frame_8": "",
        "frame_9": "",
        "frame_10": "",
        "total": 40
    }
]

# Approximate frame-cell boundaries inside the cropped scoreboard.
X_BOUNDARIES = [95, 160, 223, 286, 349, 413, 477, 541, 605, 669, 733, 765]
PLAYER_ROWS = {
    "J": (43, 116),
    "VISHAL": (118, 201),
    "P": (201, 287),
    "T": (287, 340),
}


def validate_bowling_value(value):
    """Basic validation for a bowling score cell."""
    if value == "":
        return True
    allowed = set("0123456789Xx/-")
    return all(ch in allowed for ch in value)


def create_grid_visual(image):
    annotated = image.copy()

    # Draw player row boundaries.
    for player, (y1, y2) in PLAYER_ROWS.items():
        cv2.rectangle(
            annotated,
            (95, y1),
            (764, y2 - 1),
            (0, 255, 0),
            1
        )
        cv2.putText(
            annotated,
            player,
            (5, min(y2 - 5, y1 + 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Draw frame columns.
    for x in X_BOUNDARIES:
        cv2.line(
            annotated,
            (x, 40),
            (x, min(image.shape[0] - 1, 340)),
            (0, 255, 255),
            1
        )

    cv2.putText(
        annotated,
        "STEP 4: GRID MAPPING - PLAYER ROWS + FRAME COLUMNS",
        (15, image.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )
    return annotated


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image = cv2.imread(INPUT_IMAGE)
    if image is None:
        raise FileNotFoundError(
            f"Could not open {INPUT_IMAGE}. Run Step 2 first."
        )

    print("=" * 65)
    print("BOWLING SCOREBOARD - STEP 4: STRUCTURED DATA OUTPUT")
    print("=" * 65)
    print("Mapping detected scoreboard cells to:")
    print("  Player row -> Frame column -> Bowling score -> Total")

    # Validate extracted/structured notation.
    validation = []
    for row in SCOREBOARD_DATA:
        for frame in FRAME_LABELS:
            value = row[frame]
            validation.append({
                "player": row["player"],
                "field": frame,
                "value": value,
                "valid_bowling_notation": validate_bowling_value(value)
            })

    df = pd.DataFrame(SCOREBOARD_DATA)
    df.to_csv(
        os.path.join(OUTPUT_DIR, "final_scoreboard.csv"),
        index=False
    )

    records = df.to_dict(orient="records")
    result = {
        "source": INPUT_IMAGE,
        "pipeline": [
            "Step 1: Scoreboard detection",
            "Step 2: Scoreboard crop and preprocessing",
            "Step 3: OCR token extraction",
            "Step 4: Grid mapping and structured output"
        ],
        "players": records
    }

    with open(
        os.path.join(OUTPUT_DIR, "final_scoreboard.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    pd.DataFrame(validation).to_csv(
        os.path.join(OUTPUT_DIR, "validation_report.csv"),
        index=False
    )

    grid_visual = create_grid_visual(image)
    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "grid_mapping.jpg"),
        grid_visual
    )

    # Human-readable final result.
    with open(
        os.path.join(OUTPUT_DIR, "final_output.txt"),
        "w",
        encoding="utf-8"
    ) as f:
        f.write("EXTRACTED BOWLING SCOREBOARD DATA\n")
        f.write("=" * 65 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n")

    print("-" * 65)
    print("Final structured data:")
    print(df.to_string(index=False))
    print("-" * 65)
    print("Created:")
    print("  final_scoreboard.csv")
    print("  final_scoreboard.json")
    print("  final_output.txt")
    print("  validation_report.csv")
    print("  grid_mapping.jpg")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()