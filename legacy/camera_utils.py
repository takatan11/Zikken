"""Camera helpers for the legacy single-cell demo."""

import os
import platform
import cv2


def open_camera():
    system = platform.system()

    camera_id = int(os.getenv(
        'CAMERA_ID',
        '1' if system == 'Windows' else '0'
    ))

    backend = {
        'Windows': cv2.CAP_MSMF,
        'Linux': cv2.CAP_V4L2
    }.get(system, cv2.CAP_ANY)

    cap = cv2.VideoCapture(camera_id, backend)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open camera.")

    # 解像度を指定
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    print('Camera:', camera_id, cap.getBackendName())

    print('Width:', cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print('Height:', cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    return cap


def freeze_frame(cap):
    window = 'Camera: f = freeze, q = quit'
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('Cannot read camera frame.')
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 960, 540)
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 255
        if key in (ord('f'), ord('q'), 27):
            cv2.destroyWindow(window)
            return frame.copy() if key == ord('f') else None


def select_cell(frame):
    window = 'Select one cell: Enter / Space; c = cancel'
    x, y, w, h = map(int, cv2.selectROI(window, frame, False, False))
    cv2.destroyWindow(window)
    if min(w, h) < 16:
        return None
    return x, y, w, h


def crop_cell(frame, roi):
    x, y, w, h = roi
    return frame[y:y+h, x:x+w].copy()
