"""Play a timed CPU battle using the Windows camera pose classifier."""

import argparse
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
from ultralytics import YOLO

from pose_preview import PENDING, STABLE_SECONDS, classify_pose
from pose_test import open_camera


ROOT = Path(__file__).resolve().parents[1]
MOVES = ('CHARGE', 'GUARD', 'ATTACK')
STANDING = 'STANDING'
COUNTDOWN_SECONDS = 3
REVEAL_SECONDS = 2
CARD_SIZE = 310
BACKGROUND = (31, 26, 20)
PANEL = (50, 42, 32)
WHITE = (248, 246, 235)
MUTED = (184, 187, 181)
YELLOW = (95, 226, 255)


class Battle:
    def __init__(self):
        self.round = 1
        self.player_energy = 0
        self.cpu_energy = 0
        self.phase = 'READY'
        self.message = 'Press SPACE to start'
        self.cpu_display = STANDING
        self.cpu_move = None
        self.candidate = PENDING
        self.candidate_since = 0.0
        self.last_sample_at = 0.0
        self.deadline = 0.0

    def start_round(self, now):
        legal = MOVES if self.cpu_energy else MOVES[:2]
        self.cpu_move = random.choice(legal)
        self.cpu_display = STANDING
        self.candidate = PENDING
        self.candidate_since = now
        self.last_sample_at = now
        self.deadline = now + COUNTDOWN_SECONDS
        self.phase = 'COUNTDOWN'
        self.message = 'Hold your pose through the countdown'

    def update(self, pose, captured_at, now):
        if self.phase == 'REVEAL' and now >= self.deadline:
            if self.cpu_display != STANDING:
                self.round += 1
            self.start_round(now)
            return
        if self.phase != 'COUNTDOWN':
            return

        if captured_at <= self.deadline:
            self.last_sample_at = captured_at
            if pose != self.candidate:
                self.candidate = pose
                self.candidate_since = captured_at
        if now < self.deadline:
            return

        player = self.candidate
        stable_for = self.last_sample_at - self.candidate_since
        sample_age = self.deadline - self.last_sample_at
        if player not in MOVES or stable_for < STABLE_SECONDS or sample_age > STABLE_SECONDS:
            self.message = 'Pose unclear. Retrying this round.'
        elif player == 'ATTACK' and self.player_energy == 0:
            self.message = 'No energy. Charge first. Retrying this round.'
        else:
            self.resolve(player)
        self.deadline = now + REVEAL_SECONDS
        if self.phase != 'FINISHED':
            self.phase = 'REVEAL'

    def resolve(self, player):
        cpu = self.cpu_move
        self.cpu_display = cpu
        self.player_energy += int(player == 'CHARGE') - int(player == 'ATTACK')
        self.cpu_energy += int(cpu == 'CHARGE') - int(cpu == 'ATTACK')
        self.message = f'{player} vs {cpu}'
        if player == 'ATTACK' and cpu == 'CHARGE':
            self.message += '   |   YOU WIN'
            self.phase = 'FINISHED'
        elif cpu == 'ATTACK' and player == 'CHARGE':
            self.message += '   |   CPU WINS'
            self.phase = 'FINISHED'

    def countdown(self, now):
        return max(1, math.ceil(self.deadline - now))


def load_cards(directory):
    cards = {}
    for name in (STANDING, *MOVES):
        path = directory / f'{name.lower()}.png'
        card = np.full((CARD_SIZE, CARD_SIZE, 3), PANEL, dtype=np.uint8)
        try:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8),
                                 cv2.IMREAD_UNCHANGED)
        except (OSError, cv2.error):
            image = None
        if image is None:
            print(f'Image unavailable: {path}', flush=True)
            label(card, name, CARD_SIZE // 2, CARD_SIZE // 2, 0.9, YELLOW, center=True)
        else:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            h, w = image.shape[:2]
            scale = CARD_SIZE / max(h, w)
            w, h = max(1, round(w * scale)), max(1, round(h * scale))
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            x, y = (CARD_SIZE - w) // 2, (CARD_SIZE - h) // 2
            area = card[y:y + h, x:x + w]
            if image.shape[2] == 4:
                weight = image[:, :, 3:4].astype(np.float32) / 255
                area[:] = np.rint(image[:, :, :3] * weight + area * (1 - weight))
            else:
                area[:] = image
        cards[name] = card
    return cards


def label(canvas, value, x, y, scale=0.6, color=WHITE, center=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if center:
        (width, _), _ = cv2.getTextSize(value, font, scale, 2)
        x -= width // 2
    cv2.putText(canvas, value, (x, y), font, scale, color, 2, cv2.LINE_AA)


def render(frame, cards, battle, now):
    screen = np.full((525, 920, 3), BACKGROUND, dtype=np.uint8)
    label(screen, 'CC LEMON  /  CPU BATTLE', 25, 37, 0.8)
    label(screen, f'ROUND {battle.round}', 740, 37, 0.7, YELLOW)
    label(screen, f'YOU   ENERGY {battle.player_energy}', 25, 81)
    label(screen, f'CPU   ENERGY {battle.cpu_energy}', 585, 81)

    video = screen[98:408, 25:515]
    video[:] = PANEL
    h, w = frame.shape[:2]
    scale = min(video.shape[1] / w, video.shape[0] / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (video.shape[1] - w) // 2, (video.shape[0] - h) // 2
    video[y:y + h, x:x + w] = cv2.resize(frame, (w, h))
    screen[98:408, 585:895] = cards[battle.cpu_display]

    if battle.phase == 'COUNTDOWN':
        label(screen, str(battle.countdown(now)), 550, 271, 1.5, YELLOW, center=True)
        if (battle.candidate in MOVES
                and battle.last_sample_at - battle.candidate_since >= STABLE_SECONDS):
            cv2.rectangle(video, (0, 0), (video.shape[1], 36), BACKGROUND, -1)
            label(video, f'POSE  {battle.candidate}', 12, 25, 0.55, YELLOW)
    label(screen, battle.message, 460, 452, 0.75, YELLOW, center=True)
    label(screen, 'SPACE  Start     R  Reset     Q / ESC  Quit', 460, 497, 0.53, MUTED, center=True)
    return screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    cards = load_cards(ROOT / 'assets')
    model = YOLO(str(ROOT / 'yolo11n-pose.pt'))
    cap, frame = open_camera(args.camera)
    window = 'CC Lemon Game - CPU Battle'
    battle = Battle()
    try:
        # Initialize YOLO before the first countdown so startup time is excluded.
        model(frame, conf=0.5, iou=0.3, verbose=False)
        while True:
            captured_at = time.monotonic()
            frame = cv2.flip(frame, 1)
            pose = PENDING
            if battle.phase == 'COUNTDOWN' and captured_at <= battle.deadline:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (500, max(1, round(500 * h / w))))
                result = model(frame, conf=0.5, iou=0.3, verbose=False)[0]
                points = result.keypoints
                if points is not None and len(points.xy) == 1 and points.conf is not None:
                    pose = classify_pose(points.xy[0].cpu().numpy(), points.conf[0].cpu().numpy())
                frame = result.plot()
            now = time.monotonic()
            battle.update(pose, captured_at, now)
            cv2.imshow(window, render(frame, cards, battle, now))
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord('r'):
                battle = Battle()
            if key == ord(' ') and battle.phase == 'READY':
                battle.start_round(time.monotonic())
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError('Camera frame read failed.')
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
