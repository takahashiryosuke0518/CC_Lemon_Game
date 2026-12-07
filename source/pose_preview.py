"""Preview provisional CC Lemon pose recognition with the local camera."""
import argparse
import time

import cv2
import numpy as np
from ultralytics import YOLO

from pose_measure import angle
from pose_test import open_camera


PENDING = 'PENDING'
MIN_CONFIDENCE = 0.5
STABLE_SECONDS = 0.3


def classify_pose(points, confidence):
    """Classify one person's COCO joints, or return PENDING."""
    shoulders = points[5:7]
    elbows = points[7:9]
    wrists = points[9:11]
    hips = points[11:13]
    required = [5, 6, 9, 10, 11, 12]
    if (not np.isfinite(points[required]).all()
            or not np.all(confidence[required] >= MIN_CONFIDENCE)):
        return PENDING

    shoulder_width = np.linalg.norm(shoulders[0] - shoulders[1])
    torso_height = hips[:, 1].mean() - shoulders[:, 1].mean()
    if shoulder_width < 1 or torso_height < 1:
        return PENDING

    wrist_height = (wrists[:, 1] - shoulders[:, 1]) / torso_height
    wrist_gap = np.linalg.norm(wrists[0] - wrists[1]) / shoulder_width

    if np.all(wrist_height <= -0.25):
        return 'GUARD'

    wrist_to_hip = np.linalg.norm(wrists - hips, axis=1) / shoulder_width
    if (wrist_gap >= 0.9 and np.all(wrist_to_hip <= 0.65)
            and np.isfinite(elbows).all()
            and np.all(confidence[7:9] >= MIN_CONFIDENCE)):
        if all(angle(shoulders[i], elbows[i], wrists[i]) < 155 for i in range(2)):
            return 'CHARGE'

    if wrist_gap <= 0.4 and np.all((-0.10 <= wrist_height) & (wrist_height <= 0.45)):
        return 'ATTACK'
    return PENDING


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    model = YOLO('yolo11n-pose.pt')
    cap, frame = open_camera(args.camera)
    window = 'CC Lemon pose preview - Q / Esc to exit'
    candidate = PENDING
    candidate_since = time.monotonic()
    try:
        while True:
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (500, max(1, round(500 * h / w))))
            result = model(frame, conf=0.5, iou=0.3, verbose=False)[0]
            keypoints = result.keypoints
            detected = PENDING
            if keypoints is not None and len(keypoints.xy) == 1 and keypoints.conf is not None:
                detected = classify_pose(keypoints.xy[0].cpu().numpy(),
                                         keypoints.conf[0].cpu().numpy())

            now = time.monotonic()
            if detected != candidate:
                candidate = detected
                candidate_since = now
            shown = candidate if now - candidate_since >= STABLE_SECONDS else PENDING

            display = result.plot()
            cv2.rectangle(display, (0, 0), (display.shape[1], 38), (28, 28, 28), -1)
            cv2.putText(display, f'Pose: {shown}', (10, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, display)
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
