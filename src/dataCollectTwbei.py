import os
import traceback
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# mobile camera 1
capture = cv2.VideoCapture(1)
# webcam 0
# capture = cv2.VideoCapture(0)

hd = HandDetector(maxHands=1)
hd2 = HandDetector(maxHands=1)

base_dir = "dataset"
c_dir = "A"
os.makedirs(os.path.join(base_dir, c_dir), exist_ok=True)
count = len(os.listdir(os.path.join(base_dir, c_dir)))

offset = 15
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
    (0, 5), (0, 17),
]

try:
    while True:
        try:
            ret, frame = capture.read()
            if not ret or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            fh, fw, _ = frame.shape

            hands, _ = hd.findHands(frame, draw=False, flipType=True)
            canvas = np.ones((400, 400, 3), np.uint8) * 255
            skeleton1 = None

            if hands:
                x, y, w, h = hands[0]["bbox"]
                x1 = max(0, x - offset)
                y1 = max(0, y - offset)
                x2 = min(fw, x + w + offset)
                y2 = min(fh, y + h + offset)

                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    handz, _ = hd2.findHands(crop, draw=True, flipType=True)
                    if handz:
                        pts = handz[0]["lmList"]
                        _, _, cw, ch = handz[0]["bbox"]
                        ox = ((400 - cw) // 2) - 15
                        oy = ((400 - ch) // 2) - 15

                        for start_idx, end_idx in connections:
                            p1 = (int(pts[start_idx][0] + ox), int(pts[start_idx][1] + oy))
                            p2 = (int(pts[end_idx][0] + ox), int(pts[end_idx][1] + oy))
                            cv2.line(canvas, p1, p2, (0, 255, 0), 3)

                        for i in range(21):
                            pt = (int(pts[i][0] + ox), int(pts[i][1] + oy))
                            cv2.circle(canvas, pt, 2, (0, 0, 255), 1)

                        skeleton1 = canvas.copy()
                        cv2.imshow("Live Skeleton", skeleton1)

            cv2.putText(
                frame,
                f"dir={c_dir}  count={count}  [Enter=Save | Tab=Next | Esc=Exit]",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Live Reel", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # Esc
                break
            elif key == 9:  # Tab
                c_dir = "A" if c_dir == "Z" else chr(ord(c_dir) + 1)
                target_dir = os.path.join(base_dir, c_dir)
                os.makedirs(target_dir, exist_ok=True)
                count = len(os.listdir(target_dir))
                print(f"Switched to letter '{c_dir}' (existing count: {count})")
            elif key in (13, 10):  # Enter (CR / LF)
                if skeleton1 is not None:
                    target_dir = os.path.join(base_dir, c_dir)
                    save_path = os.path.join(target_dir, f"{count}.jpg")
                    cv2.imwrite(save_path, skeleton1)
                    print(f"Saved {save_path}")
                    count += 1
                else:
                    print("No hand skeleton detected; nothing saved.")

        except Exception:
            print("==", traceback.format_exc())
finally:
    capture.release()
    cv2.destroyAllWindows()
