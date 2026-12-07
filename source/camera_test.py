"""Camera-only preview. No frames are saved or sent anywhere."""
import argparse
import sys
import time

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    for name, backend in [('DirectShow', cv2.CAP_DSHOW), ('MSMF', cv2.CAP_MSMF), ('AUTO', cv2.CAP_ANY)]:
        cap = cv2.VideoCapture(args.camera, backend)
        try:
            if not cap.isOpened():
                print(f'{name}: open failed', flush=True)
                continue
            frame = None
            for _ in range(12):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    break
                time.sleep(0.05)
            else:
                print(f'{name}: frame read failed', flush=True)
                continue
            print(f'Camera opened: {name}, {frame.shape[1]}x{frame.shape[0]}. Press Q or Esc to exit.', flush=True)
            window = 'Camera test - Q or Esc to exit'
            while True:
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    print('Frame read failed after opening.', file=sys.stderr)
                    return 1
            return 0
        finally:
            cap.release()
            cv2.destroyAllWindows()
    print('Camera unavailable. Check Windows camera permissions and other apps; try --camera 1.', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
