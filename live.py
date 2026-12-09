# ============================================================
# Live Camera Caption Generator - BLIP Fine-Tuned
# ============================================================
# Requirements:
#   pip install torch transformers pillow opencv-python
#
# Usage:
#   python live_caption.py
#
# Controls:
#   SPACE  - Freeze / unfreeze frame for captioning
#   Q      - Quit
# ============================================================

import cv2
import torch
import time
import threading
import numpy as np
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# ---- PATHS (update these) ----------------------------------
MODEL_DIR        = r"G:\Projects\dl-proj\fine_tuned_blip\merged_model"
PROCESSOR_SOURCE = "Salesforce/blip-image-captioning-base"
# ------------------------------------------------------------

# ---- Config ------------------------------------------------
NUM_BEAMS            = 5
NUM_RETURN_SEQUENCES = 5
MAX_NEW_TOKENS       = 50
CAPTION_INTERVAL_SEC = 3      # seconds between auto-caption refreshes
CAMERA_INDEX         = 0      # 0 = default webcam
WINDOW_NAME          = "BLIP Live Caption"

# Overlay panel size (top-right corner)
PANEL_W = 380
PANEL_H = 320
PANEL_MARGIN = 12            # gap from top-right edge
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Load model
# ============================================================
print("=" * 55)
print("  BLIP Live Caption Generator")
print("=" * 55)
print(f"\n  Device     : {DEVICE}")
print(f"  Model path : {MODEL_DIR}\n")

print("Loading processor...")
processor = BlipProcessor.from_pretrained(PROCESSOR_SOURCE)

print("Loading model...")
model = BlipForConditionalGeneration.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.float32
)
model = model.to(DEVICE)
model.eval()
print(f"Model ready on {DEVICE}.\n")
print("=" * 55)
print("  Controls:")
print("  SPACE  - Freeze / Unfreeze frame")
print("  Q      - Quit")
print("=" * 55 + "\n")


# ============================================================
# Caption generation
# ============================================================
def generate_captions(pil_image):
    inputs = processor(
        images=pil_image.convert("RGB"),
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            num_beams=NUM_BEAMS,
            num_return_sequences=NUM_RETURN_SEQUENCES,
            max_new_tokens=MAX_NEW_TOKENS,
            early_stopping=True,
            output_scores=True,
            return_dict_in_generate=True
        )

    sequences  = outputs.sequences
    seq_scores = outputs.sequences_scores
    probs      = torch.softmax(seq_scores, dim=0).tolist()
    captions   = processor.batch_decode(sequences, skip_special_tokens=True)

    results = sorted(zip(captions, probs), key=lambda x: x[1], reverse=True)
    return results


# ============================================================
# Overlay drawing
# ============================================================
COLORS = [
    (255, 100,  60),   # blue   (BGR)
    (200,  60, 220),   # purple
    ( 50, 200,  50),   # green
    ( 20, 200, 230),   # yellow
    ( 50,  50, 230),   # red
]
MEDALS = ["1st", "2nd", "3rd", "4th", "5th"]


def draw_overlay(frame, results, frozen, inference_ms):
    """
    Draw a compact semi-transparent overlay in the TOP-RIGHT corner.
    The rest of the frame is the full camera feed.
    """
    h, w = frame.shape[:2]

    # Panel position: top-right with margin
    px = w - PANEL_W - PANEL_MARGIN
    py = PANEL_MARGIN
    px2 = w - PANEL_MARGIN
    py2 = py + PANEL_H

    # --- Semi-transparent background -----------------------
    sub    = frame[py:py2, px:px2]
    black  = np.zeros_like(sub)
    frame[py:py2, px:px2] = cv2.addWeighted(black, 0.72, sub, 0.28, 0)

    # Rounded-ish border
    border_color = (0, 220, 255) if frozen else (0, 255, 140)
    cv2.rectangle(frame, (px, py), (px2, py2), border_color, 1)

    # --- Header --------------------------------------------
    status = "FROZEN" if frozen else "LIVE"
    status_color = (0, 220, 255) if frozen else (0, 255, 140)

    cv2.putText(frame, "BLIP CAPTION",
                (px + 8, py + 18),
                cv2.FONT_HERSHEY_DUPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(frame, status,
                (px + 8, py + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{inference_ms:.0f} ms",
                (px + 90, py + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 110, 110), 1, cv2.LINE_AA)

    cv2.line(frame, (px + 6, py + 40), (px2 - 6, py + 40), (55, 55, 55), 1)

    # --- Captions ------------------------------------------
    if not results:
        cv2.putText(frame, "Generating...",
                    (px + 8, py + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    else:
        y = py + 54
        for i, (caption, conf) in enumerate(results):
            color = COLORS[i]
            pct   = conf * 100

            # Medal + pct
            cv2.putText(frame, f"{MEDALS[i]}  {pct:.1f}%",
                        (px + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
            y += 14

            # Caption (truncate to fit one line ~45 chars)
            short = caption if len(caption) <= 45 else caption[:43] + ".."
            cv2.putText(frame, short,
                        (px + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
            y += 12

            # Confidence bar
            bar_max  = PANEL_W - 20
            bar_fill = max(int(bar_max * conf), 4)
            cv2.rectangle(frame,
                          (px + 8, y),
                          (px + 8 + bar_max, y + 4),
                          (45, 45, 45), -1)
            cv2.rectangle(frame,
                          (px + 8, y),
                          (px + 8 + bar_fill, y + 4),
                          color, -1)
            y += 10

            # Thin divider
            cv2.line(frame, (px + 6, y), (px2 - 6, y), (40, 40, 40), 1)
            y += 6

    # --- Bottom hint ---------------------------------------
    cv2.putText(frame, "SPACE: freeze  |  Q: quit",
                (px + 8, py2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 80, 80), 1, cv2.LINE_AA)

    # --- Frozen full-frame border --------------------------
    if frozen:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 220, 255), 2)


# ============================================================
# Background captioning thread
# ============================================================
class CaptionWorker:
    def __init__(self):
        self.results      = []
        self.running      = True
        self.new_frame    = None
        self.lock         = threading.Lock()
        self.inference_ms = 0.0
        self._thread      = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, pil_image):
        with self.lock:
            self.new_frame = pil_image

    def _loop(self):
        while self.running:
            frame_to_process = None
            with self.lock:
                if self.new_frame is not None:
                    frame_to_process = self.new_frame
                    self.new_frame   = None

            if frame_to_process is not None:
                t0 = time.time()
                try:
                    res = generate_captions(frame_to_process)
                except Exception as e:
                    print(f"[Caption error] {e}")
                    res = []
                elapsed = (time.time() - t0) * 1000
                with self.lock:
                    self.results      = res
                    self.inference_ms = elapsed
            else:
                time.sleep(0.05)

    def get(self):
        with self.lock:
            return list(self.results), self.inference_ms

    def stop(self):
        self.running = False


# ============================================================
# Main loop
# ============================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera index {CAMERA_INDEX}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    worker       = CaptionWorker()
    frozen       = False
    frozen_frame = None
    last_submit  = 0.0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    print("Camera started. Press SPACE to freeze, Q to quit.\n")

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Full frame = camera feed; overlay drawn on top
        display_frame = frozen_frame.copy() if frozen else raw_frame.copy()

        # Auto-submit every CAPTION_INTERVAL_SEC in live mode
        now = time.time()
        if not frozen and (now - last_submit) >= CAPTION_INTERVAL_SEC:
            pil = Image.fromarray(cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB))
            worker.submit(pil)
            last_submit = now

        results, inf_ms = worker.get()

        # Draw compact top-right overlay only
        draw_overlay(display_frame, results, frozen, inf_ms)

        cv2.imshow(WINDOW_NAME, display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break

        elif key == ord(' '):
            if frozen:
                frozen       = False
                frozen_frame = None
                print("Unfrozen — resuming live captioning.")
            else:
                frozen       = True
                frozen_frame = raw_frame.copy()
                pil          = Image.fromarray(cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB))
                worker.submit(pil)
                last_submit  = time.time()
                print("Frame frozen — captioning...")

    worker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    main()