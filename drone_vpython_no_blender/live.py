"""Live two-camera mode. Place beside reconstruct.py and main.py."""
import argparse
from collections import deque
from time import monotonic
from pathlib import Path

import cv2
import numpy as np
import sys


import json

PROFILE = Path(__file__).with_name("marker_colors.json")


def sample_color(frame):
    x, y, w, h = cv2.selectROI("Select red patch", frame, False, False)
    cv2.destroyWindow("Select red patch")
    if not w or not h:
        return None
    hsv = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv.reshape(-1, 3).astype(float).T
    # Unwrap red around zero so hues 179 and 1 are neighbors.
    hue = (hue + 90) % 180 - 90
    keep = (abs(hue) < 30) & (sat > 30) & (val > 12)
    if keep.sum() < 5:
        print("Select a larger, colored patch inside the red object.")
        return None
    pad = 3
    lo, hi = np.percentile(hue[keep], [5, 95])
    return [int(lo-pad), int(hi+pad),
            max(30, int(np.percentile(sat[keep], 10)) - 4*pad),
            max(12, int(np.percentile(val[keep], 10)) - 3*pad)]


def detect_red(frame, camera_index, profiles):
    default = [-10, 10, 110, 55]
    lo, hi, sat, val = profiles.get('1' if camera_index == 0 else str(camera_index), default)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue = (hsv[:, :, 0].astype(np.int16) + 90) % 180 - 90
    mask = ((hue >= lo) & (hue <= hi) & (hsv[:, :, 1] >= sat)
            & (hsv[:, :, 2] >= val)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    max_area = mask.size * 0.08
    candidates = [i for i in range(1, count)
                  if 12 <= stats[i, cv2.CC_STAT_AREA] <= max_area]
    if candidates:
        return centers[max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])]
    return None

CALIB = Path(__file__).with_name("live_calibration.npz")
BOARD = (7, 7)


def corners(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, points = cv2.findChessboardCorners(gray, BOARD)
    if ok:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .001)
        return cv2.cornerSubPix(gray, points, (5, 5), (-1, -1), criteria)


def oriented(points, origin, axis):
    grid = points.reshape(BOARD[1], BOARD[0], 1, 2)
    for layout in (grid, grid.swapaxes(0, 1)):
        for rows in (layout, layout[::-1]):
            for view in (rows, rows[:, ::-1]):
                if np.array_equal(view[0, 0], origin) and np.array_equal(view[0, -1], axis):
                    return view.reshape(-1, 1, 2).copy()


def select_pair(frames, found):
    selected = []
    for index, (frame, points) in enumerate(zip(frames, found)):
        grid = points.reshape(BOARD[1], BOARD[0], 2)
        ends = np.array([grid[0, 0], grid[0, -1], grid[-1, 0], grid[-1, -1]])
        clicks = []
        window = 'Select board corners'
        def click(event, x, y, flags, data):
            if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
                distances = np.linalg.norm(ends - [x, y], axis=1)
                nearest = int(distances.argmin())
                if distances[nearest] < 18 and (not clicks or (nearest ^ clicks[0]) in (1, 2)):
                    clicks.append(nearest)
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, click)
        try:
            while len(clicks) < 2:
                image = frame.copy()
                for i, point in enumerate(ends):
                    color = (0, 255, 0) if i in clicks else (0, 255, 255)
                    cv2.circle(image, tuple(point.astype(int)), 7, color, 2)
                target = 'A' if not clicks else 'B'
                cv2.putText(image, f'View {index+1}: click {target} | ESC: skip', (6, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                cv2.imshow(window, image)
                if cv2.waitKey(20) & 255 == 27:
                    return None
        finally:
            cv2.destroyWindow(window)
        selected.append(oriented(points, ends[clicks[0]].reshape(1, 2), ends[clicks[1]].reshape(1, 2)))
    return selected


def calibrate(samples, size, ids, square):
    grid = np.zeros((np.prod(BOARD), 3), np.float32)
    grid[:, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2) * square
    objects = [grid] * len(samples)
    left, right = map(list, zip(*samples))
    _, k1, d1, _, _ = cv2.calibrateCamera(objects, left, size, None, None)
    _, k2, d2, _, _ = cv2.calibrateCamera(objects, right, size, None, None)
    rms, _, _, _, _, r, t, _, _ = cv2.stereoCalibrate(
        objects, left, right, k1, d1, k2, d2, size, flags=cv2.CALIB_FIX_INTRINSIC)
    print(f"Stereo RMS: {rms:.2f} px")
    if not np.isfinite(rms) or rms > 2:
        raise RuntimeError("Poor calibration. Repeat with a stationary board at each capture.")
    np.savez(CALIB, k1=k1, d1=d1, k2=k2, d2=d2, r=r, t=t, size=size, ids=ids)


def position(points, cal):
    if any(p is None for p in points):
        return None
    uv = [cv2.undistortPoints(p.reshape(1, 1, 2), cal[k], cal[d],
                              P=cal[k]).reshape(2, 1)
          for p, k, d in zip(points, ('k1', 'k2'), ('d1', 'd2'))]
    matrices = [cal['k1'] @ np.eye(3, 4), cal['k2'] @ np.column_stack((cal['r'], cal['t']))]
    h = cv2.triangulatePoints(*matrices, *uv).ravel()
    if abs(h[3]) < 1e-10:
        return None
    xyz = h[:3] / h[3]
    for matrix, pixel in zip(matrices, uv):
        q = matrix @ np.r_[xyz, 1.]
        if q[2] <= 0 or not np.isfinite(q).all() or np.linalg.norm(q[:2]/q[2]-pixel.ravel()) > 4:
            return None
    return np.array([xyz[0], xyz[2], -xyz[1]])


def match_camera_view(frame, reference, gamma, sharpness):
    # Estimate midtone brightness on a sparse grid before drawing overlays.
    levels = [np.median(cv2.cvtColor(img[::8, ::8], cv2.COLOR_BGR2GRAY))
              for img in (frame, reference)]
    source, target = np.clip(levels, 8, 247) / 255.0
    wanted = np.clip(np.log(target) / np.log(source), .45, 1.8)
    gamma = .9 * gamma + .1 * wanted
    table = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    view = cv2.LUT(frame, table)
    if sharpness:
        blurred = cv2.GaussianBlur(view, (0, 0), 1.0)
        view = cv2.addWeighted(view, 1 + sharpness, blurred, -sharpness, 0)
    return view, gamma


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preview', 'calibrate', 'live'])
    parser.add_argument('--cams', nargs=2, type=int, default=[0, 1])
    parser.add_argument('--square-mm', type=float)
    parser.add_argument('--motion-scale', type=float, default=8.0,
                        help='Visual multiplier for displacement from the first valid point')
    parser.add_argument('--trail-seconds', type=float, default=3.0,
                        help='Lifetime of each trail point in seconds')
    args = parser.parse_args()
    if not np.isfinite(args.trail_seconds) or args.trail_seconds <= 0:
        parser.error('--trail-seconds must be positive and finite')
    if not np.isfinite(args.motion_scale) or args.motion_scale <= 0:
        parser.error('--motion-scale must be positive and finite')
    if len(set(args.cams)) != 2:
        parser.error("Choose two different camera indices")
    if args.mode == 'calibrate' and not (args.square_mm and args.square_mm > 0):
        parser.error("Provide the measured --square-mm")
    cal = None
    if args.mode == 'live':
        if not CALIB.exists():
            parser.error("Run calibrate first")
        with np.load(CALIB) as data:
            cal = dict(data)
        from coordinates import to_vpython
        from drone import Drone
        from scene import create_scene
        from vpython import curve, rate, color
        drone = None
        trail_times = deque()
    profiles = json.loads(PROFILE.read_text()) if PROFILE.exists() else {}
    gamma = 1.0
    sharpness = .45
    caps = []
    samples = []
    try:
        for index in args.cams:
            backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY
            cap = cv2.VideoCapture(index, backend)
            caps.append(cap)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera {index}")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        while True:
            if not all(cap.grab() for cap in caps):
                raise RuntimeError("Camera disconnected")
            pair = [cap.retrieve() for cap in caps]
            if not all(ok for ok, frame in pair):
                raise RuntimeError("Frame unavailable")
            frames = [frame for ok, frame in pair]
            if frames[0].shape != frames[1].shape:
                raise RuntimeError("Both cameras must support the same resolution")
            size = frames[0].shape[1::-1]
            views = frames.copy()
            if 0 in args.cams and 1 in args.cams:
                slot = args.cams.index(0)
                views[slot], gamma = match_camera_view(frames[slot], frames[1-slot], gamma, sharpness)
            status = 'ESC: exit'
            if args.mode == 'calibrate':
                found = [corners(frame) for frame in frames]
                for frame, pts in zip(views, found):
                    if pts is not None:
                        cv2.drawChessboardCorners(frame, BOARD, pts, True)
                status = f'{len(samples)}/15 SPACE: capture'
            if args.mode == 'preview':
                raw_frames = [frame.copy() for frame in frames]
                status = 'C: sample color | ESC: exit'
            if args.mode in ('preview', 'live'):
                detection_frames = views if args.mode == 'live' else frames
                pts = [detect_red(frame, index, profiles)
                       for frame, index in zip(detection_frames, args.cams)]
                for frame, p in zip(views, pts):
                    if p is not None:
                        cv2.circle(frame, tuple(p.astype(int)), 8, (0, 255, 0), 2)
            if args.mode == 'live':
                if tuple(cal['size']) != size or list(cal['ids']) != args.cams:
                    raise RuntimeError("Use the calibrated camera order and resolution")
                xyz = position(pts, cal)
                status = 'Check stereo geometry' if all(p is not None for p in pts) else 'Waiting for marker'
                if xyz is not None:
                    if drone is None:
                        origin = xyz.copy()
                        create_scene(origin.reshape(1, 3))
                        drone = Drone(to_vpython(origin))
                        trail = curve(color=color.yellow, radius=.008)
                    delta = xyz - origin
                    pos = to_vpython(origin + args.motion_scale * delta)
                    drone.move_to(pos)
                    trail.append(pos=pos)
                    trail_times.append(monotonic())
                    status = f'Tracking | from start: {100 * np.linalg.norm(delta):.1f} cm'
                if drone is not None:
                    cutoff = monotonic() - args.trail_seconds
                    while trail_times and trail_times[0] <= cutoff:
                        trail.pop(0)
                        trail_times.popleft()
                    rate(60)
            for index, frame in zip(args.cams, views):
                cv2.putText(frame, f'Cam {index}  {status}', (8, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 255), 1)
            cv2.imshow('Live cameras', np.hstack(views))
            key = cv2.waitKey(1) & 255
            if key in (ord('+'), ord('='), ord('-')):
                sharpness = min(1.5, max(0., sharpness + (-.15 if key == ord('-') else .15)))
            if key == ord('f') and 0 in args.cams and sys.platform == 'win32':
                caps[args.cams.index(0)].set(cv2.CAP_PROP_SETTINGS, 1)
            if args.mode == 'preview' and key == ord('c'):
                for index, raw in zip(args.cams, raw_frames):
                    if index == 0:
                        print('Cam 0 uses the color profile of Cam 1.')
                        continue
                    print(f'Camera {index}: select a patch inside the red object, press Enter.')
                    profile = sample_color(raw)
                    if profile is not None:
                        profiles[str(index)] = profile
                        PROFILE.write_text(json.dumps(profiles))
            if key in (27, ord('q')):
                break
            if args.mode == 'calibrate' and key == 32 and all(p is not None for p in found):
                aligned = select_pair(frames, found)
                if aligned is None:
                    continue
                samples.append(aligned)
                if len(samples) == 15:
                    calibrate(samples, size, args.cams, args.square_mm / 1000)
                    break
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
