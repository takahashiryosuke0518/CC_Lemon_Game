"""YOLO11n-pose camera preview. Does not record or transmit camera frames."""
import argparse
import time
import cv2
from ultralytics import YOLO

POINTS = [(5, 'L shoulder'), (6, 'R shoulder'), (7, 'L elbow'),
          (8, 'R elbow'), (9, 'L wrist'), (10, 'R wrist'),
          (11, 'L hip'), (12, 'R hip')]

def open_camera(index):
    for name, backend in [('DirectShow', cv2.CAP_DSHOW), ('MSMF', cv2.CAP_MSMF), ('AUTO', cv2.CAP_ANY)]:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            for _ in range(12):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    print(f'Camera opened: {name}, {frame.shape[1]}x{frame.shape[0]}', flush=True)
                    return cap, frame
                time.sleep(0.05)
        cap.release()
    raise RuntimeError('Cannot open camera. Check camera permissions and other apps, or try --camera 1.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    # First use may download model weights from Ultralytics.
    model = YOLO('yolo11n-pose.pt')
    cap, frame = open_camera(args.camera)
    window = 'YOLO pose test - Q / Esc to exit'
    last_print = 0.0
    try:
        while True:
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (500, max(1, round(500 * h / w))))
            result = model(frame, conf=0.5, iou=0.3, verbose=False)[0]
            annotated = result.plot()
            kp = result.keypoints
            now = time.monotonic()
            if now - last_print >= 1:
                last_print = now
                if kp is None or len(kp.xy) == 0:
                    print('No person detected', flush=True)
                elif len(kp.xy) != 1:
                    print(f'{len(kp.xy)} people detected; show one person for coordinate output', flush=True)
                elif kp.conf is None:
                    print('Keypoint confidence unavailable', flush=True)
                else:
                    xy = kp.xy[0].cpu().numpy()
                    confidence = kp.conf[0].cpu().numpy()
                    print(' | '.join(f'{label}: ({xy[i,0]:.0f}, {xy[i,1]:.0f}) conf={confidence[i]:.2f}'
                                     for i, label in POINTS), flush=True)
            cv2.imshow(window, annotated)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError('Camera frame read failed.')
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
