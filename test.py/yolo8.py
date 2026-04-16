import cv2
import numpy as np
import time
import os
import csv
import threading
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO


# ╔══════════════════════════════════════════════════════════════╗
#  CẤU HÌNH HỆ THỐNG
# ╚══════════════════════════════════════════════════════════════╝
class Config:
    # CAMERA_ID           = "rtsp://admin:fpt12345@10.134.159.149:554/unicaststream/1"
    CAMERA_ID           = 1
    MODEL_NAME          = 'yolov8n.pt'     # yolov8s.pt nếu máy mạnh hơn
    CONF_THRES          = 0.35             # Giảm để bắt vật nhỏ hơn
    IOU_THRES           = 0.45
    INPUT_SIZE          = 480
    INFER_EVERY_N       = 2                # Frame skipping

    # Ngưỡng phát hiện phá hoại
    SCENE_CHANGE_THRES  = 12.0             # % pixel đổi → xoay/lật camera
    ROTATION_THRES      = 25.0             # % → xoay đột ngột mạnh (báo ngay)
    ALARM_DURATION      = 3.0             # Giây duy trì để ALARM
    CALIB_DURATION      = 5

    BLUR_RATIO          = 0.38             # blur < base*ratio → mờ/sơn
    SPRAY_RATIO         = 0.20             # blur < base*ratio RẤT thấp → xịt sơn
    INTEGRITY_THRES     = 0.45
    DARK_THRES          = 18

    # Block: dùng box lớn nhất thay vì tổng → chống false alarm nhóm người
   # MAX_PERSON_BLOCK    = 0.40             # 1 người chiếm >40% → che sát cam
   # TOTAL_BLOCK_THRES   = 0.50            # Tổng người + blur thấp → che cam

    LOITER_SECONDS      = 8.0
    TRACK_MEMORY        = 60

    # Vật thể đáng ngờ — mở rộng thêm và giảm ngưỡng
    THREAT_CLASSES      = [
        'cell phone', 'bottle', 'cup', 'backpack', 'handbag',
        'umbrella', 'scissors', 'knife', 'spray can'
    ]
    THREAT_AREA_MIN     = 0.12             # Giảm từ 0.22 → bắt vật xa hơn

    ALERT_DIR           = "alerts"
    LOG_FILE            = "alerts/event_log.csv"
    RECORD_DURATION     = 12.0


# ╔══════════════════════════════════════════════════════════════╗
#  CAMERA THREAD
# ╚══════════════════════════════════════════════════════════════╝
class CameraThread:
    def __init__(self, src: int = 0):
        self.cap             = cv2.VideoCapture(src)
        self.ret, self.frame = self.cap.read()
        self.lock            = threading.Lock()
        self.running         = True
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()

    def _loop(self):
        while self.running:
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self.lock:
                        self.ret, self.frame = ret, frame
            time.sleep(0.008)

    def read(self):
        with self.lock:
            if self.ret and self.frame is not None:
                return True, self.frame.copy()
        return False, None

    def release(self):
        self.running = False
        time.sleep(0.12)
        self.cap.release()


# ╔══════════════════════════════════════════════════════════════╗
#  GHI LOG CSV
# ╚══════════════════════════════════════════════════════════════╝
class EventLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._path = path
        if not os.path.exists(path):
            with open(path, 'w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(['Thời gian', 'Sự kiện', 'Chi tiết', 'Score'])

    def log(self, event: str, detail: str, score: int):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(self._path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([ts, event, detail, score])
        print(f"[LOG] {ts} | {event} | {detail} | score={score}")


# ╔══════════════════════════════════════════════════════════════╗
#  HỆ THỐNG CHÍNH
# ╚══════════════════════════════════════════════════════════════╝
class TitanGuardUltimate:
    def __init__(self):
        self.cfg = Config()
        print("╔═══════════════════════════════════════════╗")
        print("║   TITAN GUARD ULTIMATE — Đang khởi động   ║")
        print("╚═══════════════════════════════════════════╝")

        self.model  = YOLO(self.cfg.MODEL_NAME)
        os.makedirs(self.cfg.ALERT_DIR, exist_ok=True)
        self.logger = EventLogger(self.cfg.LOG_FILE)

        # Baseline
        self.baseline_blur: float       = 0.0
        self.ref_gray                   = None
        self.is_ready: bool             = False
        self.calib_start: float         = time.time()
        self.prev_gray                  = None

        # Alarm
        self.tamper_start: float | None = None
        self.last_alarm_logged: float   = 0.0

        # Xoay đột ngột: instant alert (không cần chờ 3s)
        self.rotation_alert_until: float = 0.0  # thời điểm hiện alert xoay

        # Recording
        self.is_recording: bool         = False
        self.video_writer               = None
        self.record_start: float        = 0.0

        # FPS, frame skip, cache
        self.prev_t: float              = 0.0
        self.frame_count: int           = 0
        self.last_person_boxes: list    = []
        self.last_threats: list         = []    # list of (x1,y1,x2,y2,name,conf)
        self.last_person_mask           = None
        self.last_integrity: float      = 1.0

        # Tracking / Loitering
        self.track_history: dict        = defaultdict(lambda: [time.time(), 0, 0])
        self.loitering_ids: set         = set()

    # ─── Helpers ───────────────────────────────────────────────────

    def _calc_integrity(self, gray, person_boxes) -> float:
        if self.ref_gray is None:
            return 1.0
        s = 0.5
        g = cv2.resize(gray, None, fx=s, fy=s)
        r = cv2.resize(self.ref_gray, None, fx=s, fy=s)
        mask = np.ones(g.shape, dtype=np.uint8) * 255
        for (x1, y1, x2, y2) in person_boxes:
            cv2.rectangle(mask,
                (max(0, int((x1-50)*s)), max(0, int((y1-50)*s))),
                (min(mask.shape[1], int((x2+50)*s)), min(mask.shape[0], int((y2+50)*s))),
                0, -1)
        res = cv2.matchTemplate(g, r, cv2.TM_CCOEFF_NORMED, mask=mask)
        return float(cv2.minMaxLoc(res)[1])

    def _start_recording(self, frame, w: int, h: int):
        if self.is_recording:
            return
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        vid = f"{self.cfg.ALERT_DIR}/ALARM_{ts}.avi"
        img = f"{self.cfg.ALERT_DIR}/ALARM_{ts}.jpg"
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.video_writer = cv2.VideoWriter(vid, fourcc, 12.0, (w, h))
        self.is_recording = True
        self.record_start = time.time()
        cv2.imwrite(img, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.logger.log("ALARM_STARTED", vid, 0)

    def _stop_record_if_done(self):
        if self.is_recording and time.time() - self.record_start > self.cfg.RECORD_DURATION:
            self.is_recording = False
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None

    def _manual_snapshot(self, frame):
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"{self.cfg.ALERT_DIR}/SNAP_{ts}.jpg"
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(f"[SNAP] Đã chụp: {path}")

    # ─── Vẽ threat box đẹp hơn ─────────────────────────────────────
    def _draw_threat(self, img, x1, y1, x2, y2, name: str, conf: float, now: float):
        """Vẽ box threat với viền nhấp nháy đỏ/cam + label đậm."""
        # Nhấp nháy: đỏ tươi ↔ cam
        pulse = (0, 0, 255) if int(now * 4) % 2 == 0 else (0, 80, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), pulse, 4)
        # Label background
        label = f"! {name}  {conf:.0%}"
        lw, lh = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
        ly = max(y1 - 10, lh + 4)
        cv2.rectangle(img, (x1, ly - lh - 4), (x1 + lw + 6, ly + 2), pulse, -1)
        cv2.putText(img, label, (x1 + 3, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    # ─── Vẽ UI bars ────────────────────────────────────────────────
    def _draw_top_bar(self, img, status: str, color, fps: float, w: int, n_person: int):
        cv2.rectangle(img, (0, 0), (w, 88), (10, 10, 10), -1)
        cv2.line(img, (0, 88), (w, 88), color, 2)
        cv2.putText(img, status, (16, 64), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
        cv2.putText(img, f"FPS {int(fps)}", (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 240, 100), 2)
        cv2.putText(img, f"TITAN GUARD ULTIMATE", (w - 330, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 255), 1)
        cv2.putText(img, f"People:{n_person}", (w - 140, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2)

    def _draw_debug_bar(self, img, blur_val, integrity, blocked_pct, shift, score, h):
        cv2.rectangle(img, (0, h - 30), (img.shape[1], h), (10, 10, 10), -1)
        txt = (f"Blur:{int(blur_val)}  Int:{integrity:.2f}  "
               f"Block:{int(blocked_pct*100)}%  Shift:{shift:.1f}%  Score:{score}")
        cv2.putText(img, txt, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 210), 1)

    # ─── Main Loop ─────────────────────────────────────────────────
    def run(self):
        cap = CameraThread(self.cfg.CAMERA_ID)
        time.sleep(1.0)

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            now = time.time()
            fps = 1.0 / (now - self.prev_t) if self.prev_t > 0 else 0.0
            self.prev_t = now

            h, w    = frame.shape[:2]
            display = frame.copy()
            gray    = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2GRAY)
            blur_val   = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            bright_val = float(np.mean(gray))

            # ══ 1. CALIBRATION ════════════════════════════════════════
            if not self.is_ready:
                elapsed = int(now - self.calib_start)
                cv2.rectangle(display, (0, 0), (w, h), (0, 55, 55), -1)
                cv2.putText(display,
                    f"CALIBRATING {elapsed}/{self.cfg.CALIB_DURATION}s",
                    (w//5, h//2), cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 255, 200), 3)
                cv2.putText(display, "Giu yen camera...",
                    (w//4, h//2+55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

                if now - self.calib_start > self.cfg.CALIB_DURATION:
                    if blur_val > 18:
                        self.baseline_blur = blur_val
                        self.ref_gray      = gray.copy()
                        self.prev_gray     = gray.copy()
                        self.is_ready      = True
                        print(f"[OK] Baseline xong — Blur={int(blur_val)}")
                        self.logger.log("SYSTEM_READY", f"blur={int(blur_val)}", 0)
                    else:
                        self.calib_start = now
                cv2.imshow("Titan Guard Ultimate", display)
                if cv2.waitKey(1) == ord('q'):
                    break
                continue

            # ══ 2. SCENE SHIFT / ROTATION DETECTION ═══════════════════
            scene_shift = 0.0
            immediate_rotation = False
            if self.prev_gray is not None:
                diff        = cv2.absdiff(gray, self.prev_gray)
                scene_shift = float(np.sum(diff > 30)) / (h * w) * 100.0

                # Xoay đột ngột mạnh (>25%) → alert ngay, không chờ 3s
                if scene_shift > self.cfg.ROTATION_THRES:
                    immediate_rotation = True
                    self.rotation_alert_until = now + 4.0  # giữ alert 4 giây
                    self.logger.log("ROTATION_DETECTED",
                                   f"shift={scene_shift:.1f}%", 120)
                    print(f"[ALERT] XoAY ĐỘT NGỘT: {scene_shift:.1f}%")

                # Auto-reset baseline nếu shift rất lớn
                if scene_shift > self.cfg.ROTATION_THRES:
                    self.ref_gray      = gray.copy()
                    self.baseline_blur = blur_val

            self.prev_gray = gray.copy()

            # ══ 3. YOLO + ByteTrack (Frame Skipping) ══════════════════
            self.frame_count += 1
            if self.frame_count % self.cfg.INFER_EVERY_N == 0:
                results = self.model.track(
                    frame, verbose=False,
                    conf=self.cfg.CONF_THRES,
                    iou=self.cfg.IOU_THRES,
                    imgsz=self.cfg.INPUT_SIZE,
                    tracker="bytetrack.yaml",
                    persist=True
                )[0]

                person_boxes  = []
                threats       = []          # [(x1,y1,x2,y2,name,conf)]
                person_mask   = np.zeros((h, w), dtype=np.uint8)
                loitering_now = set()

                for box in results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls_name        = self.model.names[int(box.cls)]
                    conf            = float(box.conf[0])
                    area_pct        = ((x2-x1)*(y2-y1)) / (w*h)
                    track_id        = int(box.id[0]) if box.id is not None else -1
                    cx, cy          = (x1+x2)//2, (y1+y2)//2

                    # ── Người ──────────────────────────────────────────
                    if cls_name == 'person':
                        person_boxes.append((x1, y1, x2, y2))
                        cv2.rectangle(person_mask, (x1, y1), (x2, y2), 255, -1)

                        if track_id >= 0:
                            if track_id not in self.track_history:
                                self.track_history[track_id] = [now, cx, cy]
                            else:
                                self.track_history[track_id][1] = cx
                                self.track_history[track_id][2] = cy

                            t_in = now - self.track_history[track_id][0]
                            loitering = t_in > self.cfg.LOITER_SECONDS
                            if loitering:
                                loitering_now.add(track_id)

                            box_color = (0, 100, 255) if loitering else (255, 215, 0)
                            cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)
                            lbl = f"ID:{track_id} {conf:.2f}"
                            if loitering:
                                lbl += f" {int(t_in)}s!"
                            cv2.putText(display, lbl, (x1, y1-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)
                        else:
                            cv2.rectangle(display, (x1, y1), (x2, y2), (255, 215, 0), 2)

                    # ── Vật thể đáng ngờ ──────────────────────────────
                    if cls_name in self.cfg.THREAT_CLASSES and area_pct > self.cfg.THREAT_AREA_MIN:
                        threats.append((x1, y1, x2, y2, cls_name.upper(), conf))

                # Vẽ tất cả threat boxes (nhấp nháy)
                for (tx1, ty1, tx2, ty2, tname, tconf) in threats:
                    self._draw_threat(display, tx1, ty1, tx2, ty2, tname, tconf, now)

                # Dọn track history cũ
                stale = [tid for tid, v in self.track_history.items()
                         if now - v[0] > self.cfg.TRACK_MEMORY]
                for tid in stale:
                    del self.track_history[tid]

                self.loitering_ids     = loitering_now
                self.last_person_boxes = person_boxes
                self.last_threats      = threats
                self.last_person_mask  = person_mask

            else:
                person_boxes = self.last_person_boxes
                threats      = self.last_threats
                person_mask  = (self.last_person_mask
                                if self.last_person_mask is not None
                                else np.zeros((h, w), dtype=np.uint8))

                for (x1, y1, x2, y2) in person_boxes:
                    cv2.rectangle(display, (x1, y1), (x2, y2), (200, 190, 0), 1)
                for (tx1, ty1, tx2, ty2, tname, tconf) in threats:
                    self._draw_threat(display, tx1, ty1, tx2, ty2, tname, tconf, now)

            # Integrity mỗi 5 frames
            if self.frame_count % 5 == 0:
                self.last_integrity = self._calc_integrity(gray, person_boxes)
            integrity = self.last_integrity

            person_pct = float(np.sum(person_mask == 255)) / (w * h)

            # Box lớn nhất trong số person boxes → tránh false alarm nhóm người
            max_person_pct = 0.0
            if person_boxes:
                max_person_pct = max(
                    ((x2-x1)*(y2-y1)) / (w*h)
                    for (x1, y1, x2, y2) in person_boxes
                )

            # ══ 4. SCORING ════════════════════════════════════════════
            score   = 0
            reasons = []

            # Xịt sơn / làm mờ rất nặng (blur cực thấp, không có người che)
            if blur_val < self.baseline_blur * self.cfg.SPRAY_RATIO and person_pct < 0.3:
                score += 110; reasons.append(f"XIT SON/MO {int(blur_val)}")

            # Làm mờ nhẹ hơn (che tay, giấy)
            elif blur_val < self.baseline_blur * self.cfg.BLUR_RATIO:
                score += 75;  reasons.append(f"LAM MO {int(blur_val)}")

            # Integrity thay đổi (che một phần bằng băng dính, sticker)
            if integrity < self.cfg.INTEGRITY_THRES:
                score += 70;  reasons.append(f"INTEGRITY {integrity:.2f}")

            # Tối đột ngột
            if bright_val < self.cfg.DARK_THRES:
                score += 90;  reasons.append("TOI")

            # Vật thể đe dọa (điện thoại, chai áp sát cam)
            if threats:
                score += 85;  reasons.append(f"VAT NGUY HIEM: {threats[0][4]}")

            # 1 người che sát camera (box lớn nhất > 40%)
            if max_person_pct > self.cfg.MAX_PERSON_BLOCK:
                score += 100; reasons.append(f"CHE CAM {int(max_person_pct*100)}%")

            # Nhiều người + mờ (nhóm tụ lại + có người che thêm)
            elif person_pct > self.cfg.TOTAL_BLOCK_THRES and blur_val < self.baseline_blur * 0.6:
                score += 80;  reasons.append(f"NHOM CHE+MO {int(person_pct*100)}%")

            # Loitering
            if self.loitering_ids:
                score += 60;  reasons.append(f"LOITERING ID{sorted(self.loitering_ids)}")

            # Xoay camera (scene shift vừa / không cần đủ 3s)
            if scene_shift > self.cfg.SCENE_CHANGE_THRES:
                score += 120; reasons.append(f"XOAY {scene_shift:.1f}%")

            # ══ 5. ALARM STATE MACHINE ════════════════════════════════
            show_rotation_alert = now < self.rotation_alert_until

            if score >= 75:
                if self.tamper_start is None:
                    self.tamper_start = now
                duration = now - self.tamper_start
            else:
                if not show_rotation_alert:
                    self.tamper_start = None
                duration = (now - self.tamper_start) if self.tamper_start else 0.0

            status = "AN TOAN"
            color  = (0, 220, 80)

            # Cảnh báo XOAY ngay lập tức (không chờ 3s)
            if immediate_rotation or show_rotation_alert:
                status = f"CANH BAO: XOAY CAMERA DOT NGOT! {scene_shift:.0f}%"
                color  = (0, 165, 255)
                if int(now * 6) % 2 == 0:
                    cv2.rectangle(display, (0, 0), (w, h), (0, 130, 255), 12)

            # ALARM đỏ sau 3s
            if self.tamper_start is not None and duration > self.cfg.ALARM_DURATION:
                status = f"CANH BAO DO  {' | '.join(reasons)}"
                color  = (0, 0, 255)
                if int(now * 6) % 2 == 0:
                    cv2.rectangle(display, (0, 0), (w, h), (0, 0, 220), 14)
                self._start_recording(display, w, h)

                if now - self.last_alarm_logged > 5:
                    self.logger.log("ALARM", " | ".join(reasons), score)
                    self.last_alarm_logged = now

            elif self.tamper_start is not None and not show_rotation_alert:
                status = f"CANH BAO VANG ({duration:.1f}s): {reasons[0] if reasons else '?'}"
                color  = (0, 165, 255)

            self._stop_record_if_done()

            # ══ 6. RENDER UI ══════════════════════════════════════════
            if self.is_recording:
                if int(now * 2) % 2 == 0:
                    cv2.circle(display, (w - 30, 30), 10, (0, 0, 255), -1)
                    cv2.putText(display, "REC", (w-85, 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if self.video_writer is not None:
                    self.video_writer.write(display)

            # Loitering warning giữa màn hình
            if self.loitering_ids:
                cv2.putText(display, f"LOITERING ID{sorted(self.loitering_ids)}",
                            (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 255), 2)

            blocked_pct = max(person_pct, max_person_pct)
            self._draw_top_bar(display, status, color, fps, w, len(person_boxes))
            self._draw_debug_bar(display, blur_val, integrity, blocked_pct, scene_shift, score, h)
            display= cv2.resize(display, (1280, 720))
            cv2.imshow("Titan Guard Ultimate", display)

            # ══ 7. PHÍM TẮT ═══════════════════════════════════════════
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.ref_gray      = gray.copy()
                self.baseline_blur = blur_val
                self.prev_gray     = gray.copy()
                self.logger.log("MANUAL_RESET", f"blur={int(blur_val)}", 0)
                print("[R] Baseline reset thủ công!")
            elif key == ord('s'):
                self._manual_snapshot(display)

        print("\n[SYSTEM] Đang tắt...")
        cap.release()
        if self.video_writer is not None:
            self.video_writer.release()
        cv2.destroyAllWindows()


# ╔══════════════════════════════════════════════════════════════╗
if __name__ == "__main__":
    TitanGuardUltimate().run()