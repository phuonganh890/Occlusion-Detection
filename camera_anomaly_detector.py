"""
=================================================================
 CAMERA ANOMALY DETECTOR - Phat hien Camera Bat thuong

 UU TIEN 1: Phat hien che khuat (Occlusion)
   - Full den (tat den / che kin)
   - Full mau / bi phu mau dong nhat >=30%
   - Nhoe / mo dot ngot (son xit, che tay, giay)

 UU TIEN 2: Phat hien xoay goc camera dot ngot
   - So sanh edge trong vung ROI nho giua 2 frame
   - Dung cv2 Canny edge detection
=================================================================
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import cv2
import numpy as np
import time
import os
import csv
import threading
from datetime import datetime

# ──────────────────────────────────────────────────────────────────
#  CẤU HÌNH
# ──────────────────────────────────────────────────────────────────
class Config:
    # --- Camera ---
    CAMERA_ID = 1                  # 0 = webcam nội địa; hoặc "rtsp://..."

    # --- Hiệu chỉnh ---
    CALIB_SECONDS = 5               # Giây calibration ban đầu

    # ═══ ƯU TIÊN 1: OCCLUSION ════════════════════════════════════

    # [1a] Full đen
    DARK_MEAN_THRES     = 20        # Giá trị trung bình greyscale < 20 → tối

    # [1b] Phủ màu đồng nhất ≥30% (quét cụm hue chiếm ưu thế)
    HUE_BINS            = 12       # Phân hoạch hue (0-179) thành 12 bin (mỗi bin 15°)
    MIN_SAT_CHROMATIC   = 50       # Độ bão hòa tối thiểu để tính là pixel màu (0-255)
    MIN_VAL_CHROMATIC   = 30       # Độ sáng tối thiểu để tính là pixel màu
    ACHROMATIC_MAX_SAT  = 40       # Mặt nạ trắng/xám: bao hoà < 40 và V > 180
    COLOR_COVER_RATIO   = 0.30     # Bin hue tang them >= 30% so voi baseline -> bao dong

    # [1b‑2] Phát hiện Frame trở nên đồng nhất màu bất thường
    # (Độ lệch chuẩn HSV-S của toàn frame quá thấp → ai đó đặt vật đồng màu)
    UNIFORM_SAT_STD_THRES = 18      # std(S) < ngưỡng → frame quá đồng nhất nghĩa là bị che

    # [1c] Nhòe / mờ
    BLUR_RATIO          = 0.35      # blur_val < baseline * ratio → báo MỜ
    SPRAY_RATIO         = 0.18      # blur_val < baseline * ratio → báo XỊT SƠN (nghiêm trọng hơn)

    # Khoảng thời gian duy trì cảnh báo Occlusion để tính ALARM
    OCCLUSION_HOLD_SEC  = 3.0       # chờ 3s liên tục để báo ALARM che khuất

    # ═══ ƯU TIÊN 2: XOAY GÓC ════════════════════════════════════

    # ROI nhỏ để so sánh cạnh (%, tính từ tâm frame)
    # Ví dụ: 0.35 → vùng ROI rộng 70% frame (từ 15% → 85%)
    ROI_CENTER_RATIO    = 0.15      # tỉ lệ tính từ tâm ra mỗi hướng

    CANNY_LOW           = 40        # Canny lower threshold
    CANNY_HIGH          = 120       # Canny upper threshold

    # Tỷ lệ (% khác biệt) so với TỔNG LƯỢNG ĐƯỜNG NÉT GỐC ban đầu
    EDGE_SHIFT_THRES    = 75.0      # % → Sai khác > 50% tổng nét vẽ gốc là báo động
    EDGE_ROTATE_THRES   = 150.0     # % → xoay đột ngột mạnh

    ROTATION_HOLD_SEC   = 10.0      # Giữ xoay 10s mới báo ALARM

    # === TRACK DIEM GOC (Optical Flow) ===========================
    POINT_TRACK_THRES   = 18       # Pixel lech khoi goc -> co the bi xoay
    POINT_ROTATE_SEC    = 10.0     # Lenh lien tuc bao nhieu giay thi bao ALARM

    # ═══ CHUNG ═══════════════════════════════════════════════════
    ALERT_DIR           = "alerts"
    LOG_FILE            = "alerts/anomaly_log.csv"

    # Tần suất ghi log lặp lại (giây)
    LOG_REPEAT_SEC      = 5.0

    # Hiển thị cửa sổ debug?
    SHOW_DEBUG_WINDOW   = True


# ──────────────────────────────────────────────────────────────────
#  CAMERA THREAD (non-blocking read)
# ──────────────────────────────────────────────────────────────────
class CameraThread:
    def __init__(self, src=0):
        # Ưu tiên CAP_ANY để tự động chọn backend tốt nhất (tránh lỗi khóa driver DSHOW)
        self.cap              = cv2.VideoCapture(src, cv2.CAP_ANY)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame  = self.cap.read()
        self.lock             = threading.Lock()
        self.running          = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self.lock:
                        self.ret, self.frame = ret, frame
            time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.ret and self.frame is not None:
                return True, self.frame.copy()
        return False, None

    def release(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


# ──────────────────────────────────────────────────────────────────
#  EVENT LOGGER (CSV)
# ──────────────────────────────────────────────────────────────────
class EventLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._path = path
        if not os.path.exists(path):
            with open(path, 'w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(['Thời gian', 'Loại cảnh báo', 'Chi tiết', 'Mức độ'])

    def log(self, alert_type: str, detail: str, severity: str = "MEDIUM"):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(self._path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([ts, alert_type, detail, severity])
        print(f"  [LOG] {ts} | {alert_type:25s} | {detail}")


# ──────────────────────────────────────────────────────────────────
#  BỘ PHÁT HIỆN CHÍNH
# ──────────────────────────────────────────────────────────────────
class CameraAnomalyDetector:
    """
    Phát hiện 2 nhóm bất thường:
      P1 (Occlusion)  → che khuất: full đen / full màu / nhòe
      P2 (Rotation)   → xoay góc cam dùng Canny edge trên ROI nhỏ
    """

    # ── Trạng thái cảnh báo ────────────────────────────────────────
    STATE_OK       = "OK"
    STATE_WARN     = "WARN"
    STATE_ALARM    = "ALARM"

    # ── Mã loại cảnh báo ──────────────────────────────────────────
    ALERT_DARK     = "CHE_KIN_TOI_DEN"
    ALERT_COLOR    = "PHU_MAU_SAC_≥30%"
    ALERT_UNIFORM  = "DONG_NHAT_BAT_THUONG"
    ALERT_BLUR     = "NHOE_MO"
    ALERT_SPRAY    = "XIT_SON_MO_MANG"
    ALERT_ROTATE   = "XOAY_GOC_DOT_NGOT"
    ALERT_SHIFT    = "DICH_CHUYEN_CANH"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.logger = EventLogger(cfg.LOG_FILE)
        os.makedirs(cfg.ALERT_DIR, exist_ok=True)

        # Baseline
        self.baseline_blur: float       = 0.0
        self.is_ready: bool             = False
        self.calib_start: float         = time.time()
        self.baseline_edge_roi          = None   # Edge map baseline hoc luc calibration
        self.baseline_color_hist        = None   # Hue histogram baseline (12 bin)
        self._baseline_white_ratio: float = 0.0 # Ty le pixel trang/xam luc calibration

        # Trạng thái occlusion (P1)
        self.occlusion_start: float | None = None
        self.last_occlusion_logged: float  = 0.0

        # Trạng thái rotation (P2)
        self.rotation_start: float | None = None
        self.last_rotation_logged: float  = 0.0

        # Snapshot
        self.last_snap_time: float = 0.0

        # === Track diem goc bang Optical Flow ===
        self.track_origin  = None   # np array (1,1,2) float32 -- vi tri goc nguoi chon
        self.track_current = None   # vi tri theo doi hien tai
        self.track_prev_gray = None # gray frame truoc (cho LK flow)
        self.point_deviate_start: float | None = None  # thoi diem bat dau lech
        self.last_point_logged: float = 0.0

    # ── Helpers ──────────────────────────────────────────────────

    def _compute_blur(self, gray: np.ndarray) -> float:
        """Laplacian variance -- thap = nhoe."""
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _on_mouse(self, event, x, y, flags, param):
        """Double-click de chon diem can theo doi."""
        if event == cv2.EVENT_LBUTTONDBLCLK:
            self.track_origin  = np.array([[[x, y]]], dtype=np.float32)
            self.track_current = np.array([[[x, y]]], dtype=np.float32)
            self.track_prev_gray = None
            self.point_deviate_start = None
            print(f"  [TRACK] Diem theo doi: ({x}, {y}) -- Double-click de chon lai")

    def _update_point_tracking(self, gray: np.ndarray, now: float):
        """
        Cap nhat vi tri diem bang LK Optical Flow.
        Tra ve (disp_px, is_deviated, deviated_sec)
        """
        if self.track_origin is None:
            return 0.0, False, 0.0

        if self.track_prev_gray is None or self.track_current is None:
            self.track_prev_gray = gray.copy()
            return 0.0, False, 0.0

        new_pt, status, _ = cv2.calcOpticalFlowPyrLK(
            self.track_prev_gray, gray,
            self.track_current, None,
            winSize=(25, 25), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01)
        )
        self.track_prev_gray = gray.copy()

        if status is None or status[0][0] == 0:
            # Mat diem -> reset ve goc
            self.track_current = self.track_origin.copy()
            self.point_deviate_start = None
            return 0.0, False, 0.0

        self.track_current = new_pt

        ox, oy = self.track_origin[0][0]
        cx, cy = new_pt[0][0]
        disp = float(((cx - ox)**2 + (cy - oy)**2) ** 0.5)

        if disp >= self.cfg.POINT_TRACK_THRES:
            if self.point_deviate_start is None:
                self.point_deviate_start = now
            deviated_sec = now - self.point_deviate_start
        else:
            self.point_deviate_start = None
            deviated_sec = 0.0

        is_deviated = self.point_deviate_start is not None
        return disp, is_deviated, deviated_sec

    def _get_roi(self, frame: np.ndarray):
        """
        Cắt vùng ROI hình chữ nhật.
        Dùng cho Canny edge so sánh góc quay. Đặt ở góc trên phải để đỡ vướng.
        """
        h, w = frame.shape[:2]
        r    = self.cfg.ROI_CENTER_RATIO * 2  # tương đương 30% chiều dài/rộng
        
        # Góc trên bên phải (Top-Right)
        y1 = 0
        y2 = min(h, int(r * h))
        x1 = max(0, int(w - r * w))
        x2 = w
        
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    def _detect_occlusion(self, frame: np.ndarray, gray: np.ndarray):
        """
        Trả về list[(alert_code, detail_str, severity)]
        theo thứ tự ưu tiên:
          1. Full đen
          2. Full màu / phủ màu ≥30%
          3. Frame đồng nhất bất thường
          4. Xịt sơn / nhòe nặng
          5. Nhòe nhẹ
        """
        alerts = []
        blur_val   = self._compute_blur(gray)
        bright_val = float(np.mean(gray))
        cfg        = self.cfg

        # [P1a] Full đen ─────────────────────────────────────────
        if bright_val < cfg.DARK_MEAN_THRES:
            alerts.append((self.ALERT_DARK,
                           f"mean_brightness={bright_val:.1f}",
                           "HIGH"))
            return alerts   # trả về ngay, không cần check thêm

        # [P1b] Phu mau >=30% -- so sanh voi BASELINE histogram hue ──────────
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        total_px = float(H.shape[0] * H.shape[1])

        color_detected = False
        dominant_ratio = 0.0
        dominant_label = ""

        # Tinh histogram hue hien tai
        bin_size  = 180 // cfg.HUE_BINS   # = 15
        curr_hist = np.zeros(cfg.HUE_BINS, dtype=np.float32)
        for i in range(cfg.HUE_BINS):
            h_lo = i * bin_size
            h_hi = h_lo + bin_size
            mask = ((H >= h_lo) & (H < h_hi)
                    & (S > cfg.MIN_SAT_CHROMATIC)
                    & (V > cfg.MIN_VAL_CHROMATIC))
            curr_hist[i] = float(np.sum(mask)) / total_px

        # So sanh voi baseline -- chi bao khi bin TANG THEM >= COLOR_COVER_RATIO
        if self.baseline_color_hist is not None:
            for i in range(cfg.HUE_BINS):
                delta = curr_hist[i] - self.baseline_color_hist[i]
                if delta >= cfg.COLOR_COVER_RATIO:
                    color_detected = True
                    dominant_ratio = curr_hist[i]
                    hue_deg        = (i * bin_size + bin_size // 2) * 2
                    dominant_label = (f"hue~{hue_deg}deg "
                                      f"curr={curr_hist[i]*100:.1f}% "
                                      f"base={self.baseline_color_hist[i]*100:.1f}% "
                                      f"delta=+{delta*100:.1f}%")
                    break

            # Kiem tra phu trang/xam tang dot ngot
            if not color_detected:
                white_mask = (S < cfg.ACHROMATIC_MAX_SAT) & (V > 180)
                white_curr = float(np.sum(white_mask)) / total_px
                white_base = self._baseline_white_ratio
                if (white_curr - white_base) >= cfg.COLOR_COVER_RATIO:
                    color_detected = True
                    dominant_ratio = white_curr
                    dominant_label = (f"trang_xam "
                                      f"curr={white_curr*100:.1f}% "
                                      f"base={white_base*100:.1f}%")
        else:
            # Chua co baseline -> fallback check tuyet doi
            for i in range(cfg.HUE_BINS):
                if curr_hist[i] >= cfg.COLOR_COVER_RATIO:
                    color_detected = True
                    dominant_ratio = curr_hist[i]
                    hue_deg = (i * bin_size + bin_size // 2) * 2
                    dominant_label = f"hue~{hue_deg}deg cover={curr_hist[i]*100:.1f}% (no baseline)"
                    break

        if color_detected:
            alerts.append((self.ALERT_COLOR, dominant_label, "HIGH"))

        # [P1b-2] Do dong nhat mau bat thuong (std cua S thap)
        sat_std     = float(np.std(S.astype(np.float32)))
        color_ratio = dominant_ratio
        if sat_std < cfg.UNIFORM_SAT_STD_THRES and color_ratio >= 0.10:
            alerts.append((self.ALERT_UNIFORM,
                           f"sat_std={sat_std:.1f}  color_cover={color_ratio*100:.1f}%",
                           "MEDIUM"))

        # [P1c] Xịt sơn / nhòe nặng / nhòe nhẹ ─────────────────
        if self.baseline_blur > 0:
            ratio = blur_val / self.baseline_blur
            if ratio < cfg.SPRAY_RATIO:
                alerts.append((self.ALERT_SPRAY,
                               f"blur={blur_val:.0f}  baseline={self.baseline_blur:.0f}  ratio={ratio:.2f}",
                               "HIGH"))
            elif ratio < cfg.BLUR_RATIO:
                alerts.append((self.ALERT_BLUR,
                               f"blur={blur_val:.0f}  baseline={self.baseline_blur:.0f}  ratio={ratio:.2f}",
                               "MEDIUM"))

        return alerts

    def _detect_rotation(self, roi_gray: np.ndarray, roi_coords: tuple):
        """
        So sánh Canny edge ROI hiện tại với BASELINE học lúc calibration.
        Trả về (edge_shift_pct, is_deviated, detail_str, roi_coords, edges)
        is_deviated=True nếu vượt ngưỡng EDGE_SHIFT_THRES.
        """
        blurred = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        edges   = cv2.Canny(blurred, self.cfg.CANNY_LOW, self.cfg.CANNY_HIGH)

        is_deviated = False
        detail      = ""
        shift_pct   = 0.0

        if self.baseline_edge_roi is not None:
            base_e = self.baseline_edge_roi
            if base_e.shape != edges.shape:
                base_e = cv2.resize(base_e, (edges.shape[1], edges.shape[0]))

            diff      = cv2.absdiff(edges, base_e)
            roi_area  = float(edges.shape[0] * edges.shape[1])
            
            diff_count      = float(np.sum(diff > 30))
            base_edges_count = float(np.sum(base_e > 30))
            curr_edges_count = float(np.sum(edges > 30))
            
            # Lấy mẫu số tối thiểu (tránh chia cho 0 nếu ảnh gốc đen/trắng không có viền)
            min_expected = roi_area * 0.005
            denominator = max(base_edges_count, min_expected)
            
            # Tính % SAI LỆCH DỰA TRÊN LƯỢNG NÉT GỐC THỰC TẾ (Không chia toàn diện tích ROI nữa)
            shift_ratio = (diff_count / denominator) * 100.0

            # 1. Báo động nếu cái GÓC NHỎ thay đổi chi tiết bản đồ quá 50%
            if shift_ratio >= self.cfg.EDGE_SHIFT_THRES:
                is_deviated = True
                detail = f"Diem tua thay doi = {shift_ratio:.0f}%"
            
            # 2. Báo động nếu Góc nhỏ bị che tối thui/bàn tay hoặc mờ kịt (mất >70% đường nét)
            elif curr_edges_count < base_edges_count * 0.3 and base_edges_count > min_expected:
                is_deviated = True
                detail = f"Mat diem tua (bi che mo), edges con = {curr_edges_count / denominator * 100.0:.0f}%"

        # Cứ đưa về chung biến shift_ratio để UI hiển thị chuẩn logic
        return shift_ratio, is_deviated, detail, roi_coords, edges

    def _save_snapshot(self, frame: np.ndarray, label: str):
        now = time.time()
        if now - self.last_snap_time < 10.0:
            return
        self.last_snap_time = now
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"{self.cfg.ALERT_DIR}/SNAP_{label}_{ts}.jpg"
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [SNAP] {path}")

    # ── Vẽ overlay ─────────────────────────────────────────────────
    @staticmethod
    def _draw_header(img, status_txt: str, color, fps: float, w: int):
        cv2.rectangle(img, (0, 0), (w, 72), (10, 10, 15), -1)
        cv2.line(img, (0, 72), (w, 72), color, 2)
        cv2.putText(img, "CAMERA ANOMALY DETECTOR",
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 255), 1)
        cv2.putText(img, f"FPS {fps:.0f}",
                    (w - 90, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 100), 1)
        cv2.putText(img, status_txt,
                    (12, 60), cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)

    @staticmethod
    def _draw_footer(img, h: int, blur_val: float, bright: float,
                     color_ratio: float, edge_pct: float, state: str):
        cv2.rectangle(img, (0, h - 28), (img.shape[1], h), (10, 10, 15), -1)
        txt = (f"Blur:{blur_val:.0f}  Bright:{bright:.0f}"
               f"  ColorCover:{color_ratio*100:.0f}%"
               f"  EdgeShift:{edge_pct:.1f}%"
               f"  [{state}]")
        cv2.putText(img, txt, (8, h - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    @staticmethod
    def _draw_roi_box(img, roi_coords, color=(0, 255, 200)):
        x1, y1, x2, y2 = roi_coords
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
        cv2.putText(img, "ROI (edge)", (x1 + 4, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    @staticmethod
    def _flash_border(img, color, w: int, h: int, now: float, freq: float = 6.0):
        if int(now * freq) % 2 == 0:
            cv2.rectangle(img, (0, 0), (w, h), color, 14)

    # ── Vòng lặp chính ─────────────────────────────────────────────
    def run(self):
        cam = CameraThread(self.cfg.CAMERA_ID)
        time.sleep(0.8)
        print("=================================================")
        print("  CAMERA ANOMALY DETECTOR - Dang khoi dong...  ")
        print("  Phim: [Q] hoac [ESC] thoat  [R] reset baseline")
        print("=================================================")

        prev_t      = time.time()
        frame_count = 0

        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            now  = time.time()
            fps  = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            frame_count += 1

            h, w    = frame.shape[:2]
            display = frame.copy()

            # Lấy vùng ROI nhỏ ở góc để tính toán Xoay góc (P2)
            roi_frame, roi_coords = self._get_roi(frame)
            roi_gray   = cv2.cvtColor(cv2.GaussianBlur(roi_frame, (5, 5), 0), cv2.COLOR_BGR2GRAY)
            
            # Gray + blur metrics toàn khung hình (P1)
            gray       = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2GRAY)
            blur_val   = self._compute_blur(gray)
            bright_val = float(np.mean(gray))

            # ═══ CALIBRATION ══════════════════════════════════════
            if not self.is_ready:
                elapsed = int(now - self.calib_start)
                cv2.rectangle(display, (0, 0), (w, h), (0, 50, 50), -1)
                cv2.putText(display, f"ĐANG HIỆU CHỈNH... {elapsed}/{self.cfg.CALIB_SECONDS}s",
                            (w // 8, h // 2), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 180), 2)
                cv2.putText(display, "Giữ yên camera, không che chắn",
                            (w // 8, h // 2 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (190, 190, 190), 1)

                if now - self.calib_start > self.cfg.CALIB_SECONDS:
                    if blur_val > 5.0:  # Hạ ngưỡng mờ phù hợp toàn hình
                        self.baseline_blur = blur_val
                        self.is_ready      = True
                        # Học baseline edge ROI ngay khi calibration xong (chỉ trên góc nhỏ)
                        blurred_init = cv2.GaussianBlur(roi_gray, (5, 5), 0)
                        self.baseline_edge_roi = cv2.Canny(
                            blurred_init, self.cfg.CANNY_LOW, self.cfg.CANNY_HIGH)
                        # Hoc baseline color histogram khi calibration xong (Toàn khung hình)
                        hsv_init = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        Hi, Si, Vi = hsv_init[:,:,0], hsv_init[:,:,1], hsv_init[:,:,2]
                        tot = float(Hi.shape[0] * Hi.shape[1])
                        bsz = 180 // self.cfg.HUE_BINS
                        self.baseline_color_hist = np.array([
                            float(np.sum((Hi >= i*bsz) & (Hi < (i+1)*bsz)
                                         & (Si > self.cfg.MIN_SAT_CHROMATIC)
                                         & (Vi > self.cfg.MIN_VAL_CHROMATIC))) / tot
                            for i in range(self.cfg.HUE_BINS)
                        ], dtype=np.float32)
                        # Luu them ty le trang/xam baseline
                        self._baseline_white_ratio = float(
                            np.sum((Si < self.cfg.ACHROMATIC_MAX_SAT) & (Vi > 180)) / tot)
                        print(f"  [OK] Calibration xong - Blur={blur_val:.0f}  Color histogram da hoc")
                        self.logger.log("SYSTEM_READY", f"baseline_blur={blur_val:.0f}", "INFO")
                    else:
                        self.calib_start = now   # ảnh tối thui hoặc bẹp dí, thử lại

                cv2.imshow("Camera Anomaly Detector", display)
                key = cv2.waitKey(20) & 0xFF
                if key in (ord('q'), 27):  # Q hoặc ESC
                    break
                continue

            # ═══ ƯU TIÊN 1: PHÁT HIỆN CHE KHUẤT TỔNG THỂ (TOÀN KHUNG HÌNH) ═════
            hsv         = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            S_channel   = hsv[:, :, 1]
            color_ratio = float(np.sum(S_channel > self.cfg.MIN_SAT_CHROMATIC)) / (h * w)

            occ_alerts  = self._detect_occlusion(frame, gray)

            # ═══ ƯU TIÊN 2: PHÁT HIỆN XOAY GÓC (GÓC MÀN HÌNH) ═══════
            edge_pct, is_deviated, rot_detail, _, edge_map = \
                self._detect_rotation(roi_gray, roi_coords)

            # Draw ROI box lên display
            self._draw_roi_box(display, roi_coords, color=(0, 230, 180))

            # ──── Xác định trạng thái tổng quát ───────────────────
            state       = self.STATE_OK
            status_txt  = "AN TOÀN"
            bar_color   = (0, 220, 80)
            alert_label = ""

            # --- Xử lý Occlusion (P1): chờ đủ 3s liên tục mới báo ---
            if occ_alerts:
                top_alert = occ_alerts[0]
                code, detail, sev = top_alert

                if self.occlusion_start is None:
                    self.occlusion_start = now

                duration = now - self.occlusion_start

                if duration >= self.cfg.OCCLUSION_HOLD_SEC:
                    # Đủ 3s → ALARM
                    state      = self.STATE_ALARM
                    bar_color  = (0, 0, 255)
                    status_txt = f"[!] ALARM CHE KHUAT: {code}  ({duration:.0f}s)"
                    alert_label = code
                    self._flash_border(display, (0, 0, 220), w, h, now)
                    self._save_snapshot(display, code)

                    if now - self.last_occlusion_logged > self.cfg.LOG_REPEAT_SEC:
                        self.logger.log(code, detail, sev)
                        self.last_occlusion_logged = now

                    for i, (c, d, _) in enumerate(occ_alerts):
                        cv2.putText(display, f"* {c}",
                                    (10, h // 2 - 20 + i * 28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2)
                else:
                    # Chưa đủ 3s → im lặng, chỉ hiện đếm nhỏ góc trái
                    wait_left = self.cfg.OCCLUSION_HOLD_SEC - duration
                    cv2.putText(display,
                                f"Dang kiem tra... {wait_left:.1f}s",
                                (10, h - 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 255), 1)
            else:
                self.occlusion_start = None

            # --- Xử lý Rotation (P2) --- chờ 10s lệch liên tục ---
            # Ưu tiên Occlusion: Không kích hoạt báo động xoay góc khi có dấu hiệu che khuất
            if is_deviated and not occ_alerts:
                if self.rotation_start is None:
                    self.rotation_start = now
                deviated_sec = now - self.rotation_start
            else:
                self.rotation_start = None
                deviated_sec = 0.0

            rotation_alarming = (
                self.rotation_start is not None
                and deviated_sec >= self.cfg.ROTATION_HOLD_SEC
            )

            if rotation_alarming:
                if now - self.last_rotation_logged > self.cfg.LOG_REPEAT_SEC:
                    self.logger.log(self.ALERT_ROTATE,
                                    f"edge_shift={edge_pct:.1f}% sustained={deviated_sec:.0f}s", "HIGH")
                    self.last_rotation_logged = now
                self._save_snapshot(display, "ROTATE")

            # Hiển thị trạng thái rotation
            if rotation_alarming and state != self.STATE_ALARM:
                if int(now * 5) % 2 == 0:
                    cv2.rectangle(display, (0, 0), (w, h), (0, 60, 255), 12)
                cv2.putText(display,
                            f"[!] ALARM XOAY GOC CAMERA  edge={edge_pct:.0f}%",
                            (10, h // 2 + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 60, 255), 2)
                state      = self.STATE_ALARM
                bar_color  = (0, 40, 255)
                status_txt = f"[!] ALARM XOAY GOC  edge={edge_pct:.0f}%"
            elif is_deviated and not occ_alerts and not rotation_alarming and state == self.STATE_OK:
                wait_left = self.cfg.ROTATION_HOLD_SEC - deviated_sec
                cv2.putText(display,
                            f"[?] Canh bao cho xac nhan... {wait_left:.0f}s",
                            (10, h // 2 + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2)
                state      = self.STATE_WARN
                bar_color  = (0, 150, 255)
                status_txt = f"[WARN] Edge lech... cho {wait_left:.0f}s"

            # ─── Vẽ header / footer ────────────────────────────────
            self._draw_header(display, status_txt, bar_color, fps, w)
            self._draw_footer(display, h, blur_val, bright_val,
                              color_ratio, edge_pct, state)

            # ─── Hiển thị edge ROI nhỏ (góc dưới phải) ────────────
            if self.cfg.SHOW_DEBUG_WINDOW:
                roi_display = cv2.cvtColor(edge_map, cv2.COLOR_GRAY2BGR)
                roi_h, roi_w = roi_display.shape[:2]
                scale = min(200 / max(roi_w, 1), 120 / max(roi_h, 1))
                roi_small = cv2.resize(roi_display,
                                       (int(roi_w * scale), int(roi_h * scale)))
                rh, rw = roi_small.shape[:2]
                px, py = w - rw - 8, h - rh - 36
                display[py:py+rh, px:px+rw] = roi_small
                cv2.putText(display, "Canny ROI",
                            (px, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 255, 200), 1)

            # ─── Tóm tắt màu debug phía dưới phải ─────────────────
            cv2.putText(display,
                        f"Sat_cover:{color_ratio*100:.0f}%  blur_ratio:{blur_val/max(self.baseline_blur,1):.2f}",
                        (10, h - 36 if h > 400 else h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 255, 160), 1)

            cv2.imshow("Camera Anomaly Detector", display)

            # ─── Phím tắt ──────────────────────────────────────────
            key = cv2.waitKey(20) & 0xFF
            if key in (ord('q'), ord('Q'), 27):  # Q, q, hoặc ESC
                print("  [Q/ESC] Thoát…")
                break
            elif key == ord('r'):
                self.baseline_blur   = blur_val
                self.is_ready        = True
                self.occlusion_start = None
                self.rotation_start = None
                # Học lại baseline edge ROI ngay lập tức
                self.baseline_edge_roi = cv2.Canny(
                    cv2.GaussianBlur(roi_gray, (5, 5), 0),
                    self.cfg.CANNY_LOW, self.cfg.CANNY_HIGH)
                print(f"  [R] Reset baseline — Blur={blur_val:.0f}  Edge ROI da reset")
                self.logger.log("MANUAL_RESET", f"blur={blur_val:.0f}", "INFO")

        cam.release()
        for _ in range(5):
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        print("  [SYSTEM] Đã tắt.")


# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = Config()
    # ── Nếu muốn dùng RTSP, thay dòng dưới: ──
    # cfg.CAMERA_ID = "rtsp://admin:password@192.168.1.100:554/stream"
    CameraAnomalyDetector(cfg).run()
