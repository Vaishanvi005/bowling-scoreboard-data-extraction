import cv2
import os
import numpy as np

INPUT_VIDEO = "input/bowling_scoreboard.mp4"
OUTPUT_DIR = "output/detected_frames"
SAMPLE_EVERY_N_FRAMES = 15


def is_scoreboard_frame(frame):
    """
    Heuristic detector designed for the provided bowling video.
    The scoreboard has:
    1. A strong blue background
    2. A yellow/white score area
    3. A grid with many bright pixels

    This is Step 1: detect frames containing the scoreboard.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Main left scoreboard area
    roi = hsv[20:250, 0:430]

    blue_ratio = np.mean(
        (roi[:, :, 0] >= 90) &
        (roi[:, :, 0] <= 130) &
        (roi[:, :, 1] > 80) &
        (roi[:, :, 2] > 60)
    )

    # Top-left region often contains yellow score/highlight elements
    top_left = hsv[20:80, 0:100]
    yellow_ratio = np.mean(
        (top_left[:, :, 0] >= 15) &
        (top_left[:, :, 0] <= 40) &
        (top_left[:, :, 1] > 100) &
        (top_left[:, :, 2] > 100)
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[20:250, 0:430]
    bright_ratio = np.mean(gray > 200)

    scoreboard = (
        blue_ratio > 0.55 and
        (yellow_ratio > 0.03 or bright_ratio > 0.30)
    )

    return scoreboard, {
        "blue_ratio": float(blue_ratio),
        "yellow_ratio": float(yellow_ratio),
        "bright_ratio": float(bright_ratio),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(
            f"Could not open {INPUT_VIDEO}. "
            "Make sure bowling_scoreboard.mp4 is inside the input folder."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps else 0

    print("=" * 55)
    print("BOWLING SCOREBOARD - STEP 1: SCOREBOARD DETECTION")
    print("=" * 55)
    print(f"Video: {INPUT_VIDEO}")
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {total_frames}")
    print(f"Duration: {duration:.2f} seconds")
    print("-" * 55)
    print("Scanning video for scoreboard frames...")

    frame_index = 0
    detected = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % SAMPLE_EVERY_N_FRAMES == 0:
            found, metrics = is_scoreboard_frame(frame)

            if found:
                detected += 1

                # Full scoreboard region in this video
                x1, y1 = 5, 15
                x2, y2 = width - 5, int(height * 0.78)

                annotated = frame.copy()
                cv2.rectangle(
                    annotated, (x1, y1), (x2, y2),
                    (0, 255, 0), 3
                )
                cv2.putText(
                    annotated, "SCOREBOARD DETECTED",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

                timestamp = frame_index / fps
                output_path = os.path.join(
                    OUTPUT_DIR,
                    f"scoreboard_{frame_index:04d}_{timestamp:.2f}s.jpg"
                )
                cv2.imwrite(output_path, annotated)

                print(
                    f"[DETECTED] frame={frame_index:4d} "
                    f"time={timestamp:5.2f}s "
                    f"blue={metrics['blue_ratio']:.2f} "
                    f"yellow={metrics['yellow_ratio']:.2f} "
                    f"bright={metrics['bright_ratio']:.2f}"
                )

        frame_index += 1

    cap.release()

    print("-" * 55)
    print(f"Detection complete. Saved {detected} detected frames.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()