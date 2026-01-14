import os
import time
import pickle
import cv2
import numpy as np
import torch
from collections import deque
from threading import Thread, Lock
import logging
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

# =========================
# ONNX Runtime
# =========================
import onnxruntime as ort

# =========================
# CONFIG
# =========================
PI_STREAM_URL = "http://192.168.1.171:5000/video"

MODEL_PATH = "model.onnx"
LABEL_MAPPING_PATH = "label_mapping.pkl"  # Dùng label mapping tiếng Việt

TARGET_FRAMES = 16
NUM_CLASSES = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# UI
WINDOW_NAME = "Realtime Inference (Latest 16 Frames)"
INFO_PANEL_WIDTH = 420
UI_MIN_HEIGHT = 520
DISPLAY_MAX_FPS = 60

# Logging và TTS
PREDICTION_FILE = 'latest_prediction.txt'  # File để TTS đọc
LOG_FILE = 'recognition_log.txt'  # File log kết quả nhận diện
MIN_CONFIDENCE = 70.0  # Ngưỡng confidence tối thiểu để chấp nhận

# =========================
# SHARED STATE
# =========================
latest_frames = deque(maxlen=TARGET_FRAMES)
latest_frames_lock = Lock()

latest_result = None
latest_result_lock = Lock()

running = True

# =========================
# PREPROCESSOR
# =========================
class VideoPreprocessor:
    def __init__(self):
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def preprocess(self, frames_rgb):
        # frames_rgb: list of (224,224,3)
        arr = np.stack(frames_rgb, axis=0)
        tensor = torch.from_numpy(arr).float() / 255.0
        tensor = tensor.permute(0, 3, 1, 2)
        mean = torch.tensor(self.mean).view(1, 3, 1, 1)
        std = torch.tensor(self.std).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor.unsqueeze(0).numpy().astype(np.float32)

# =========================
# CAPTURE THREAD
# =========================
def capture_thread():
    global running
    cap = cv2.VideoCapture(PI_STREAM_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("❌ Cannot open stream")
        running = False
        return

    print("✓ Capture started")

    while running:
        ret, frame = cap.read()
        if not ret:
            continue
        with latest_frames_lock:
            latest_frames.append(frame)

    cap.release()

# =========================
# VIETNAMESE TEXT DISPLAY
# =========================
def put_vietnamese_text_cv2(img, text, position, font_size=30, color=(0, 255, 0), thickness=2):
    """
    Vẽ text tiếng Việt lên ảnh OpenCV bằng PIL
    
    Args:
        img: ảnh OpenCV (BGR)
        text: text cần vẽ
        position: tuple (x, y)
        font_size: kích thước font
        color: màu (B, G, R) cho OpenCV
        thickness: độ dày viền text (không dùng với PIL, giữ để tương thích)
    
    Returns:
        img: ảnh đã vẽ text
    """
    # Chuyển BGR -> RGB cho PIL
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # Load font (hỗ trợ cả Windows và Linux)
    try:
        import platform
        is_windows = platform.system() == 'Windows'
        
        if is_windows:
            # Windows fonts - thử các font hỗ trợ tiếng Việt
            font = None
            for font_name in ['arial.ttf', 'times.ttf', 'verdana.ttf', 'tahoma.ttf', 'calibri.ttf']:
                try:
                    font_path = f"C:/Windows/Fonts/{font_name}"
                    if os.path.exists(font_path):
                        font = ImageFont.truetype(font_path, font_size)
                        break
                except:
                    continue
            if font is None:
                font = ImageFont.load_default()
        else:
            # Linux/Raspberry Pi fonts
            font = None
            for font_name in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
                            '/usr/share/fonts/truetype/freefont/FreeSans.ttf']:
                try:
                    if os.path.exists(font_name):
                        font = ImageFont.truetype(font_name, font_size)
                        break
                except:
                    continue
            if font is None:
                font = ImageFont.load_default()
    except:
        font = ImageFont.load_default()
    
    # Chuyển màu BGR -> RGB cho PIL
    color_rgb = (color[2], color[1], color[0])
    
    # Vẽ text
    draw.text(position, text, font=font, fill=color_rgb)
    
    # Chuyển lại RGB -> BGR cho OpenCV
    img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    return img

# =========================
# LOGGING SETUP
# =========================
def setup_logging():
    """Thiết lập logging cho kết quả nhận diện"""
    logger = logging.getLogger('recognition')
    logger.setLevel(logging.INFO)
    
    # Xóa các handler cũ nếu có
    logger.handlers = []
    
    # File handler
    file_handler = logging.FileHandler(LOG_FILE, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(message)s', 
                                  datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

# =========================
# INFERENCE THREAD
# =========================
def inference_thread(onnx_session, input_name, output_name, idx_to_label, preprocessor):
    global latest_result, running
    
    logger = setup_logging()
    logger.info("="*70)
    logger.info("🔍 BẮT ĐẦU LOGGING KẾT QUẢ NHẬN DIỆN")
    logger.info("="*70)
    logger.info(f"📝 Log file: {LOG_FILE}")
    logger.info(f"📢 TTS file: {PREDICTION_FILE}")
    logger.info(f"⚙️  Cấu hình: Confidence >= {MIN_CONFIDENCE}%")
    logger.info("="*70)

    while running:
        with latest_frames_lock:
            if len(latest_frames) < TARGET_FRAMES:
                time.sleep(0.01)
                continue
            frames = list(latest_frames)  # SNAPSHOT 16 frame mới nhất

        # Convert → RGB → resize 224
        frames_rgb = []
        for f in frames:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            frames_rgb.append(rgb)

        try:
            input_tensor = preprocessor.preprocess(frames_rgb)
            outputs = onnx_session.run([output_name], {input_name: input_tensor})[0]

            probs = torch.softmax(torch.from_numpy(outputs), dim=1)
            top_probs, top_indices = torch.topk(probs, k=3, dim=1)

            results = []
            for i in range(3):
                idx = top_indices[0, i].item()
                conf = top_probs[0, i].item() * 100
                label = idx_to_label.get(idx, f"UNK_{idx}")
                results.append((label, conf))

            with latest_result_lock:
                latest_result = results
            
            # Log kết quả và ghi vào file TTS
            best_label, best_conf = results[0]
            if best_conf >= MIN_CONFIDENCE:
                # Log kết quả
                logger.info(f"Nhận diện: {best_label} (Confidence: {best_conf:.1f}%)")
                
                # Ghi vào file để TTS đọc
                try:
                    with open(PREDICTION_FILE, 'w', encoding='utf-8') as f:
                        f.write(best_label)
                    logger.info(f"📝 Đã ghi vào file TTS: '{best_label}'")
                except Exception as e:
                    logger.error(f"❌ Lỗi ghi file TTS: {e}")

        except Exception as e:
            logger.error(f"❌ Inference error: {e}")

# =========================
# DISPLAY LOOP
# =========================
def display_loop():
    global running
    last_time = time.time()

    while running:
        with latest_frames_lock:
            if not latest_frames:
                continue
            frame = latest_frames[-1].copy()  # CHỈ HIỂN THỊ FRAME MỚI NHẤT

        with latest_result_lock:
            result = latest_result

        h, w, _ = frame.shape
        canvas_h = max(h, UI_MIN_HEIGHT)

        video_pad = np.zeros((canvas_h, w, 3), dtype=np.uint8)
        video_pad[:h, :w] = frame

        panel = np.zeros((canvas_h, INFO_PANEL_WIDTH, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)

        canvas = np.hstack((video_pad, panel))
        cv2.line(canvas, (w, 0), (w, canvas_h), (80, 80, 80), 2)

        x = w + 20
        y = 40

        cv2.putText(canvas, "LATEST 16-FRAME INFERENCE", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        y += 40

        if result is None:
            cv2.putText(canvas, "Collecting frames...", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
        else:
            for i, (label, conf) in enumerate(result):
                color = (0,255,0) if i == 0 else (0,255,255)
                # Dùng hàm vẽ text tiếng Việt thay vì cv2.putText
                text = f"{i+1}. {label}: {conf:.1f}%"
                canvas = put_vietnamese_text_cv2(canvas, text, (x, y), 
                                                font_size=20, color=color)
                y += 35

        cv2.imshow(WINDOW_NAME, canvas)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False
            break

        # limit FPS
        dt = time.time() - last_time
        sleep_time = max(0, (1.0 / DISPLAY_MAX_FPS) - dt)
        time.sleep(sleep_time)
        last_time = time.time()

    cv2.destroyAllWindows()

# =========================
# MAIN
# =========================
def main():
    global running

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Missing model.onnx")
    if not os.path.exists(LABEL_MAPPING_PATH):
        raise FileNotFoundError("Missing label mapping")

    with open(LABEL_MAPPING_PATH, "rb") as f:
        label_mapping = pickle.load(f)
    idx_to_label = {v: k for k, v in label_mapping.items()}

    providers = ["CPUExecutionProvider"]
    if DEVICE == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")

    onnx_session = ort.InferenceSession(MODEL_PATH, providers=providers)
    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name

    preprocessor = VideoPreprocessor()

    Thread(target=capture_thread, daemon=True).start()
    Thread(target=inference_thread,
           args=(onnx_session, input_name, output_name, idx_to_label, preprocessor),
           daemon=True).start()

    display_loop()

    running = False
    time.sleep(0.2)

if __name__ == "__main__":
    main()
