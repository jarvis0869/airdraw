import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import threading
import time
import os
import datetime
from collections import deque

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')

# ─────────────────────────────────────────────
# SHARED STATE
# ─────────────────────────────────────────────
latest_frame = None
frame_lock   = threading.Lock()

state = {
    'index_tip':     (0, 0),
    'gesture':       'none',
    'hand_visible':  False,
    'mediapipe_fps': 0.0,
}
state_lock = threading.Lock()

# ─────────────────────────────────────────────
# COMPONENT 1 — WEBCAM CAPTURE THREAD
# ─────────────────────────────────────────────
def webcam_thread():
    global latest_frame
    for idx in [0, 1, 2]:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            break
    else:
        print('[!] Could not open any webcam (tried 0, 1, 2)')
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          30)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'[+] Webcam opened: {w}x{h}')

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        with frame_lock:
            latest_frame = frame

# ─────────────────────────────────────────────
# COMPONENT 2 — MEDIAPIPE DETECTION THREAD
# ─────────────────────────────────────────────
def get_gesture(landmarks, frame_width, frame_height):
    # landmarks is a list of NormalizedLandmark (Tasks API)
    def finger_up(tip_idx, pip_idx):
        return landmarks[tip_idx].y < landmarks[pip_idx].y

    index_up  = finger_up(8,  6)
    middle_up = finger_up(12, 10)
    ring_up   = finger_up(16, 14)
    pinky_up  = finger_up(20, 18)

    if index_up and not middle_up and not ring_up and not pinky_up:
        return 'draw'
    elif index_up and middle_up and not ring_up and not pinky_up:
        return 'pause'
    elif not index_up and not middle_up and not ring_up and not pinky_up:
        return 'undo'
    else:
        return 'none'


def mediapipe_thread():
    global state

    def run():
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.72,
            min_hand_presence_confidence=0.60,
            min_tracking_confidence=0.60,
        )
        detector = mp_vision.HandLandmarker.create_from_options(options)
        print('[+] MediaPipe HandLandmarker initialized')

        t_last = time.time()
        fps_window = deque(maxlen=30)

        while True:
            with frame_lock:
                frame = latest_frame
            if frame is None:
                time.sleep(0.005)
                continue

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = detector.detect(mp_image)

            # FPS
            now = time.time()
            fps_window.append(1.0 / max(now - t_last, 1e-6))
            t_last = now
            mp_fps = sum(fps_window) / len(fps_window)

            if results.hand_landmarks:
                lm  = results.hand_landmarks[0]  # list of NormalizedLandmark
                tip = lm[8]
                # mirror X
                x = int((1.0 - tip.x) * w)
                y = int(tip.y * h)
                gesture = get_gesture(lm, w, h)

                with state_lock:
                    state['index_tip']     = (x, y)
                    state['gesture']       = gesture
                    state['hand_visible']  = True
                    state['mediapipe_fps'] = mp_fps
            else:
                with state_lock:
                    state['hand_visible']  = False
                    state['gesture']       = 'none'
                    state['mediapipe_fps'] = mp_fps

    while True:
        try:
            run()
        except Exception as e:
            print(f'[!] MediaPipe thread crashed: {e} — restarting')
            time.sleep(1)


# ─────────────────────────────────────────────
# STROKE MANAGEMENT
# ─────────────────────────────────────────────
completed_strokes = []
active_stroke     = []
last_gesture      = 'none'
undo_triggered    = False

current_color = (255, 220, 0)
COLOR_NAMES = {
    (255, 220, 0):   'cyan',
    (0, 255, 100):   'green',
    (180, 0, 255):   'pink',
    (0, 165, 255):   'orange',
    (255, 255, 255): 'white',
}

FADE_START    = 8.0
FADE_DURATION = 3.0


def update_strokes(current_state):
    global completed_strokes, active_stroke, last_gesture, undo_triggered

    gesture = current_state['gesture']
    tip     = current_state['index_tip']

    if gesture == 'draw' and current_state['hand_visible']:
        if len(active_stroke) == 0:
            active_stroke.append(tip)
        else:
            last = active_stroke[-1]
            dist = ((tip[0]-last[0])**2 + (tip[1]-last[1])**2) ** 0.5
            if dist > 5:
                active_stroke.append(tip)

    elif gesture == 'pause' and last_gesture == 'draw':
        if len(active_stroke) > 2:
            completed_strokes.append({
                'points':     active_stroke.copy(),
                'color':      current_color,
                'created_at': time.time(),
                'alpha':      1.0,
            })
        active_stroke = []

    elif gesture == 'undo' and last_gesture != 'undo' and not undo_triggered:
        if len(completed_strokes) > 0:
            completed_strokes.pop()
        active_stroke  = []
        undo_triggered = True

    if gesture != 'undo':
        undo_triggered = False

    last_gesture = gesture


# ─────────────────────────────────────────────
# RENDERING
# ─────────────────────────────────────────────
def draw_stroke(frame, points, alpha=1.0, color=(255, 220, 0)):
    if len(points) < 2:
        return frame

    pts = [(int(p[0]), int(p[1])) for p in points]

    # Pass 1 — outer glow (always dark blue/cyan for neon look)
    overlay = frame.copy()
    for i in range(1, len(pts)):
        cv2.line(overlay, pts[i-1], pts[i], (255, 80, 0), thickness=18)
    overlay = cv2.GaussianBlur(overlay, (21, 21), 0)
    frame = cv2.addWeighted(frame, 1.0, overlay, 0.4 * alpha, 0)

    # Pass 2 — inner glow (always dark blue/cyan for neon look)
    overlay2 = frame.copy()
    for i in range(1, len(pts)):
        cv2.line(overlay2, pts[i-1], pts[i], (255, 180, 0), thickness=8)
    overlay2 = cv2.GaussianBlur(overlay2, (9, 9), 0)
    frame = cv2.addWeighted(frame, 1.0, overlay2, 0.6 * alpha, 0)

    # Pass 3 — core (uses selected color)
    for i in range(1, len(pts)):
        cv2.line(frame, pts[i-1], pts[i], color, thickness=2)

    return frame


def render_all(frame, current_state):
    now = time.time()
    for stroke in completed_strokes:
        age = now - stroke['created_at']
        if age < FADE_START:
            stroke['alpha'] = 1.0
        elif age < FADE_START + FADE_DURATION:
            stroke['alpha'] = 1.0 - ((age - FADE_START) / FADE_DURATION)
        else:
            stroke['alpha'] = 0.0
    completed_strokes[:] = [s for s in completed_strokes if s['alpha'] > 0.0]

    for stroke in completed_strokes:
        frame = draw_stroke(frame, stroke['points'], alpha=stroke['alpha'], color=stroke['color'])
    if len(active_stroke) > 1:
        frame = draw_stroke(frame, active_stroke, alpha=1.0, color=current_color)

    if current_state['hand_visible'] and current_state['gesture'] == 'draw':
        tip = current_state['index_tip']
        cv2.circle(frame, tip, 8,  (255, 255,   0), -1)
        cv2.circle(frame, tip, 12, (255, 180,   0),  2)

    return frame


def draw_hud(frame, render_fps, gesture, stroke_count):
    h, w = frame.shape[:2]
    panel = frame.copy()
    cv2.rectangle(panel, (w-240, 10), (w-10, 150), (20, 20, 20), -1)
    frame = cv2.addWeighted(frame, 0.7, panel, 0.3, 0)

    with state_lock:
        mp_fps = state['mediapipe_fps']

    lines = [
        f'Render FPS: {render_fps:.1f}',
        f'MP FPS:     {mp_fps:.1f}',
        f'Gesture:    {gesture}',
        f'Strokes:    {stroke_count}',
        f'Color:      {COLOR_NAMES.get(current_color, "custom")}',
        '[Q]quit [C]clear [1-5]clr [S]save',
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (w-235, 35 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
    return frame


# ─────────────────────────────────────────────
# MAIN — COMPONENT 3: RENDER LOOP
# ─────────────────────────────────────────────
def main():
    global current_color
    # Start daemon threads
    t1 = threading.Thread(target=webcam_thread,    daemon=True)
    t2 = threading.Thread(target=mediapipe_thread, daemon=True)
    t1.start()
    t2.start()

    # Wait for first frame
    while True:
        with frame_lock:
            if latest_frame is not None:
                break
        time.sleep(0.05)

    print('[+] AirDraw running — raise index finger to draw')

    fps_window = deque(maxlen=30)
    t_last     = time.time()

    while True:
        try:
            with frame_lock:
                frame = latest_frame.copy() if latest_frame is not None else None
            if frame is None:
                continue

            # Mirror for display
            frame = cv2.flip(frame, 1)

            with state_lock:
                current_state = state.copy()

            update_strokes(current_state)

            frame = render_all(frame, current_state)

            now = time.time()
            fps_window.append(1.0 / max(now - t_last, 1e-6))
            t_last     = now
            render_fps = sum(fps_window) / len(fps_window)

            frame = draw_hud(frame, render_fps,
                             current_state['gesture'],
                             len(completed_strokes))

            cv2.imshow('AirDraw', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                completed_strokes.clear()
                active_stroke.clear()
            elif key == ord('s'):
                fname = datetime.datetime.now().strftime('airdraw_%Y%m%d_%H%M%S.png')
                fpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
                cv2.imwrite(fpath, frame)
                print(f'[+] Saved: {fname}')
            elif key == ord('1'): current_color = (255, 220, 0)
            elif key == ord('2'): current_color = (0, 255, 100)
            elif key == ord('3'): current_color = (180, 0, 255)
            elif key == ord('4'): current_color = (0, 165, 255)
            elif key == ord('5'): current_color = (255, 255, 255)

        except Exception as e:
            print(f'[!] Render error: {e}')
            continue

    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
