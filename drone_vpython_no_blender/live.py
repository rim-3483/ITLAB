"""Live two-camera mode. Place beside reconstruct.py and main.py."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from reconstruct import detect_red

CALIB = Path(__file__).with_name("live_calibration.npz")
BOARD = (9, 6)


def corners(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, points = cv2.findChessboardCorners(gray, BOARD)
    if ok:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .001)
        return cv2.cornerSubPix(gray, points, (5, 5), (-1, -1), criteria)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preview', 'calibrate', 'live'])
    parser.add_argument('--cams', nargs=2, type=int, default=[0, 1])
    parser.add_argument('--square-mm', type=float)
    args = parser.parse_args()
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
    caps = []
    samples = []
    try:
        for index in args.cams:
            cap = cv2.VideoCapture(index)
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
            status = 'ESC: exit'
            if args.mode == 'calibrate':
                found = [corners(frame) for frame in frames]
                for frame, pts in zip(frames, found):
                    if pts is not None:
                        cv2.drawChessboardCorners(frame, BOARD, pts, True)
                status = f'{len(samples)}/15 SPACE: capture'
            if args.mode == 'live':
                if tuple(cal['size']) != size or list(cal['ids']) != args.cams:
                    raise RuntimeError("Use the calibrated camera order and resolution")
                pts = [detect_red(frame) for frame in frames]
                for frame, p in zip(frames, pts):
                    if p is not None:
                        cv2.circle(frame, tuple(p.astype(int)), 8, (0, 255, 0), 2)
                xyz = position(pts, cal)
                status = 'Waiting for red marker in both views'
                if xyz is not None:
                    pos = to_vpython(xyz)
                    if drone is None:
                        create_scene(xyz.reshape(1, 3))
                        drone = Drone(pos)
                        trail = curve(color=color.yellow, radius=.008, retain=2000)
                    drone.move_to(pos)
                    trail.append(pos=pos)
                    status = 'Tracking'
                if drone is not None:
                    rate(60)
            for index, frame in zip(args.cams, frames):
                cv2.putText(frame, f'Cam {index}  {status}', (8, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 255), 1)
            cv2.imshow('Live cameras', np.hstack(frames))
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')):
                break
            if args.mode == 'calibrate' and key == 32 and all(p is not None for p in found):
                samples.append(found)
                if len(samples) == 15:
                    calibrate(samples, size, args.cams, args.square_mm / 1000)
                    break
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
