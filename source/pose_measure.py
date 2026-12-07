"""Measure arm geometry for three candidate poses; no images are saved."""
import argparse
import math
import time
import cv2
import numpy as np
from ultralytics import YOLO
from pose_test import open_camera

NAMES = {'1': 'CHARGE', '2': 'GUARD', '3': 'ATTACK'}
LABELS = ['L shoulder', 'R shoulder', 'L elbow', 'R elbow',
          'L wrist', 'R wrist', 'L hip', 'R hip']

def angle(a, b, c):
    v1, v2 = a - b, c - b
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-6:
        return float('nan')
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / denom, -1, 1))))

def report(result, name):
    kp = result.keypoints
    if kp is None or len(kp.xy) != 1 or kp.conf is None:
        print(f'{name}: cannot measure; ensure exactly one person is visible.', flush=True)
        return
    xy = kp.xy[0].cpu().numpy()
    conf = kp.conf[0].cpu().numpy()
    print(f'\n--- {name} ---', flush=True)
    for i, label in enumerate(LABELS, 5):
        print(f'{label}: x={xy[i,0]:.1f} y={xy[i,1]:.1f} conf={conf[i]:.2f}', flush=True)
    width = float(np.linalg.norm(xy[5] - xy[6]))
    if min(conf[5:13]) < 0.5 or width < 1:
        print('Low confidence or missing point: geometry omitted. Try again.', flush=True)
        return
    print(f'Elbow angles (degrees): L={angle(xy[5],xy[7],xy[9]):.1f} R={angle(xy[6],xy[8],xy[10]):.1f}', flush=True)
    print(f'Shoulder width (pixels): {width:.1f}', flush=True)
    print(f'Wrist gap / shoulder width: {np.linalg.norm(xy[9]-xy[10])/width:.2f}', flush=True)
    print(f'Wrist-to-hip / shoulder width: L={np.linalg.norm(xy[9]-xy[11])/width:.2f} R={np.linalg.norm(xy[10]-xy[12])/width:.2f}', flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    model = YOLO('yolo11n-pose.pt')
    cap, frame = open_camera(args.camera)
    window = 'Pose measure - 1 charge / 2 guard / 3 attack / Q quit'
    print('Focus the video window and press 1, 2 or 3; measurement starts after 3 seconds. Q quits.', flush=True)
    pending_name = None
    deadline = None
    try:
        while True:
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (500, max(1, round(500*h/w))))
            result = model(frame, conf=0.5, iou=0.3, verbose=False)[0]
            display = result.plot()
            cv2.putText(display, '1 charge  2 guard  3 attack  Q quit', (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if pending_name is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    report(result, pending_name)
                    pending_name, deadline = None, None
                else:
                    cv2.putText(display, f'{pending_name}: {math.ceil(remaining)}', (8, 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if chr(key) in NAMES:
                pending_name = NAMES[chr(key)]
                deadline = time.monotonic() + 3.0
                print(f'{pending_name}: measuring in 3 seconds...', flush=True)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError('Camera frame read failed.')
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
