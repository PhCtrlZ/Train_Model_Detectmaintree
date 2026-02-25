import sys
import os
import time
import cv2

from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox
from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

from ultralytics import YOLO
from QtGui import Ui_Dialog


# -------------------------
# Helpers
# -------------------------
def cv_bgr_to_qimage(frame_bgr):
    """Convert OpenCV BGR ndarray to QImage (RGB888)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def draw_center_dots(annotated_bgr, result0, radius=2, color_bgr=(0, 0, 255)):
    """
    Vẽ chấm đỏ nhỏ tại tâm mỗi bbox lên ảnh annotated.
    - annotated_bgr: ảnh BGR đã plot bbox
    - result0: results[0] (Ultralytics)
    """
    try:
        boxes = getattr(result0, "boxes", None)
        if boxes is None or boxes.xyxy is None:
            return annotated_bgr

        xyxy = boxes.xyxy
        # xyxy có thể là torch.Tensor
        if hasattr(xyxy, "cpu"):
            xyxy = xyxy.cpu().numpy()

        h, w = annotated_bgr.shape[:2]

        for (x1, y1, x2, y2) in xyxy:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(annotated_bgr, (cx, cy), radius, color_bgr, thickness=-1)

        return annotated_bgr
    except Exception:
        return annotated_bgr


# -------------------------
# Worker base
# -------------------------
class BaseWorker(QObject):
    frame_ready = pyqtSignal(QImage)   # for live display
    finished = pyqtSignal(object)      # payload depends on job
    error = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._stop = False

    def request_stop(self):
        self._stop = True

    def stopped(self):
        return self._stop


# -------------------------
# Image detection worker
# -------------------------
class ImageDetectWorker(BaseWorker):
    def __init__(self, model: YOLO, image_paths, out_dir):
        super().__init__()
        self.model = model
        self.image_paths = image_paths
        self.out_dir = out_dir

        # Tuỳ chỉnh chấm đỏ
        self.dot_radius = 2  # bé bé
        self.dot_color = (0, 0, 255)  # đỏ (BGR)

    def run(self):
        try:
            print(f"[ImageDetectWorker] Starting processing {len(self.image_paths)} images")
            ensure_dir(self.out_dir)

            detected_paths = []
            for i, p in enumerate(self.image_paths):
                if self.stopped():
                    print("[ImageDetectWorker] Stop requested")
                    break

                print(f"[ImageDetectWorker] Processing image {i+1}/{len(self.image_paths)}: {p}")
                img = cv2.imread(p)
                if img is None:
                    print(f"[ImageDetectWorker] Failed to read image: {p}")
                    continue

                try:
                    results = self.model.predict(source=img, verbose=False)
                    annotated = results[0].plot()  # BGR ndarray (có bbox)

                    # ✅ chấm tâm bbox
                    annotated = draw_center_dots(
                        annotated, results[0],
                        radius=self.dot_radius,
                        color_bgr=self.dot_color
                    )

                    out_path = os.path.join(self.out_dir, f"detected_{os.path.basename(p)}")
                    cv2.imwrite(out_path, annotated)
                    detected_paths.append(out_path)

                    self.frame_ready.emit(cv_bgr_to_qimage(annotated))
                    time.sleep(0.001)
                except Exception as e:
                    print(f"[ImageDetectWorker] Error processing image {p}: {e}")
                    continue

            print(f"[ImageDetectWorker] Completed: {len(detected_paths)} images processed")
            self.finished.emit(detected_paths)

        except Exception as e:
            print(f"[ImageDetectWorker] Fatal error: {e}")
            import traceback
            traceback.print_exc()
            self.error.emit(f"[ImageDetectWorker] {e}")


# -------------------------
# Video detection worker
# -------------------------
class VideoDetectWorker(BaseWorker):
    def __init__(self, model: YOLO, video_path, out_dir):
        super().__init__()
        self.model = model
        self.video_path = video_path
        self.out_dir = out_dir

        # Tuỳ chỉnh chấm đỏ
        self.dot_radius = 2
        self.dot_color = (0, 0, 255)

    def run(self):
        cap = None
        writer = None
        try:
            print(f"[VideoDetectWorker] Starting video processing: {self.video_path}")
            ensure_dir(self.out_dir)

            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                error_msg = f"Cannot open input video: {self.video_path}"
                print(f"[VideoDetectWorker] {error_msg}")
                self.error.emit(error_msg)
                return

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps is None or fps <= 1:
                fps = 30.0
            print(f"[VideoDetectWorker] FPS: {fps}")

            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[VideoDetectWorker] Resolution: {w}x{h}")

            base = os.path.splitext(os.path.basename(self.video_path))[0]
            out_path = os.path.join(self.out_dir, f"{base}_detected.avi")

            # AVI + MJPG is very compatible on Windows
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            if not writer.isOpened():
                error_msg = "Cannot create VideoWriter (MJPG codec not available)"
                print(f"[VideoDetectWorker] {error_msg}")
                self.error.emit(error_msg)
                return

            frame_count = 0
            while True:
                if self.stopped():
                    print("[VideoDetectWorker] Stop requested")
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                try:
                    results = self.model.predict(source=frame, verbose=False)
                    annotated = results[0].plot()  # BGR

                    # ✅ chấm tâm bbox
                    annotated = draw_center_dots(
                        annotated, results[0],
                        radius=self.dot_radius,
                        color_bgr=self.dot_color
                    )

                    writer.write(annotated)
                    self.frame_ready.emit(cv_bgr_to_qimage(annotated))
                    frame_count += 1
                    if frame_count % 10 == 0:
                        print(f"[VideoDetectWorker] Processed {frame_count} frames")
                    time.sleep(0.001)
                except Exception as e:
                    print(f"[VideoDetectWorker] Error processing frame: {e}")
                    continue

            print(f"[VideoDetectWorker] Video processing complete: {frame_count} frames processed")
            self.finished.emit(out_path)

        except Exception as e:
            print(f"[VideoDetectWorker] Fatal error: {e}")
            import traceback
            traceback.print_exc()
            self.error.emit(f"[VideoDetectWorker] {e}")

        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception as e:
                print(f"[VideoDetectWorker] Error releasing capture: {e}")
            try:
                if writer is not None:
                    writer.release()
            except Exception as e:
                print(f"[VideoDetectWorker] Error releasing writer: {e}")


# -------------------------
# Main App
# -------------------------
class ObjectDetectionApp(QDialog):
    def __init__(self):
        super().__init__()
        self.ui = Ui_Dialog()
        self.ui.setupUi(self)

        self.best_pt_path = None
        self.image_folder = None
        self.video_path = None

        self.detected_image_paths = []
        self.current_image_index = 0

        self.model = None

        self.thread = None
        self.worker = None

        self.ui.label.setAlignment(Qt.AlignCenter)

        # Button connections
        self.ui.bt.clicked.connect(self.pick_pt)
        self.ui.folder.clicked.connect(self.pick_image_folder)
        self.ui.video.clicked.connect(self.pick_video)

        self.ui.start.clicked.connect(self.start_job)
        self.ui.stop.clicked.connect(self.stop_job)

        self.ui.skip.clicked.connect(self.next_image)
        self.ui.back.clicked.connect(self.prev_image)

    # ----- Display -----
    def show_qimage_on_label(self, qimg: QImage):
        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(
            self.ui.label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.ui.label.setPixmap(pix)

    def show_image_path_on_label(self, path):
        if not os.path.exists(path):
            return
        pix = QPixmap(path).scaled(
            self.ui.label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.ui.label.setPixmap(pix)

    # ----- File pickers -----
    def pick_pt(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select model file", "", "PyTorch Model (*.pt)")
        if p:
            self.best_pt_path = p
            print("Selected .pt:", p)

    def pick_image_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Select image folder", "")
        if d:
            self.image_folder = d
            self.video_path = None
            print("Selected image folder:", d)

    def pick_video(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select video file", "", "Video (*.mp4 *.avi *.mov *.mkv)")
        if p:
            self.video_path = p
            self.image_folder = None
            print("Selected video:", p)

    # ----- Start/Stop -----
    def start_job(self):
        if not self.best_pt_path:
            self.msg("Missing model", "Please select a .pt model file first.")
            return

        if not self.image_folder and not self.video_path:
            self.msg("Missing input", "Please select an image folder or a video file.")
            return

        # Check if model file exists
        if not os.path.exists(self.best_pt_path):
            self.msg("Model file error", f"Model file not found:\n{self.best_pt_path}")
            return

        try:
            print(f"[DEBUG] Loading model: {self.best_pt_path}")
            self.model = YOLO(self.best_pt_path)
            print("[DEBUG] Model loaded successfully")
        except Exception as e:
            print(f"[DEBUG] Model load error: {e}")
            import traceback
            traceback.print_exc()
            self.msg("Model load error", f"Failed to load model:\n{str(e)}")
            return

        self.ui.start.setEnabled(False)

        self.thread = QThread()

        if self.video_path:
            print(f"[DEBUG] Processing video: {self.video_path}")
            out_dir = "detected_video"
            self.worker = VideoDetectWorker(self.model, self.video_path, out_dir)
            self.worker.finished.connect(self.on_video_done)
        else:
            print(f"[DEBUG] Processing images from: {self.image_folder}")
            out_dir = "detected"
            image_paths = []
            for fn in os.listdir(self.image_folder):
                if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    full_path = os.path.join(self.image_folder, fn)
                    image_paths.append(full_path)
            image_paths.sort()

            if not image_paths:
                self.ui.start.setEnabled(True)
                self.msg("No images found", "The selected folder does not contain supported image files.")
                return

            print(f"[DEBUG] Found {len(image_paths)} images")
            self.worker = ImageDetectWorker(self.model, image_paths, out_dir)
            self.worker.finished.connect(self.on_images_done)

        self.worker.frame_ready.connect(self.show_qimage_on_label)
        self.worker.error.connect(self.on_worker_error)

        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        print("[DEBUG] Starting worker thread...")
        self.thread.start()

    def stop_job(self):
        if self.worker:
            self.worker.request_stop()
            self.msg("Stop requested", "Stopping the current process...")

    # ----- Cleanup -----
    def cleanup_thread(self):
        print("[DEBUG] Cleaning up thread...")
        try:
            if self.thread and self.thread.isRunning():
                print("[DEBUG] Thread is running, quitting...")
                self.thread.quit()
                if not self.thread.wait(3000):
                    print("[WARNING] Thread did not quit in time")
                    self.thread.terminate()
                    self.thread.wait()
        except Exception as e:
            print(f"[DEBUG] Error during cleanup: {e}")
            pass

        self.thread = None
        self.worker = None
        self.ui.start.setEnabled(True)
        print("[DEBUG] Cleanup complete")

    # ----- Callbacks -----
    def on_worker_error(self, text):
        print(f"[ERROR] Worker error: {text}")
        self.cleanup_thread()
        self.msg("Error occurred", text)

    def on_images_done(self, detected_paths):
        self.cleanup_thread()

        self.detected_image_paths = detected_paths or []
        self.current_image_index = 0

        if self.detected_image_paths:
            self.show_image_path_on_label(self.detected_image_paths[0])

        self.msg(
            "Done",
            f"Image detection finished.\nOutput folder: detected\nTotal images: {len(self.detected_image_paths)}"
        )

    def on_video_done(self, out_path):
        self.cleanup_thread()

        if out_path and os.path.exists(out_path):
            self.msg(
                "Done",
                f"Video detection finished.\nOutput file:\n{out_path}"
            )
        else:
            self.msg("Done", "Video detection finished, but output file was not found.")

    # ----- Navigation -----
    def next_image(self):
        if not self.detected_image_paths:
            return
        if self.current_image_index < len(self.detected_image_paths) - 1:
            self.current_image_index += 1
            self.show_image_path_on_label(self.detected_image_paths[self.current_image_index])

    def prev_image(self):
        if not self.detected_image_paths:
            return
        if self.current_image_index > 0:
            self.current_image_index -= 1
            self.show_image_path_on_label(self.detected_image_paths[self.current_image_index])

    # ----- Message Box-----
    def msg(self, title, text):
        QMessageBox.information(self, title, text)


if __name__ == "__main__":
    try:
        print("[DEBUG] Starting application...")
        app = QApplication(sys.argv)
        print("[DEBUG] QApplication created")

        w = ObjectDetectionApp()
        print("[DEBUG] Main window created")

        w.show()
        print("[DEBUG] Main window shown")

        print("[DEBUG] Entering event loop...")
        sys.exit(app.exec_())
    except Exception as e:
        print(f"[FATAL ERROR] Application crashed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)