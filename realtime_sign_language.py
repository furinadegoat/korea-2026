import os
import pickle
import numpy as np
import torch
import cv2
import threading
import time
from collections import deque
from PIL import Image, ImageDraw, ImageFont

# Import onnxruntime
try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False
    print("⚠️  onnxruntime chưa được cài đặt. Cài đặt bằng: pip install onnxruntime")

# Constants
NUM_CLASSES = 100
TARGET_FRAMES = 16
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class VideoPreprocessor:
    """Preprocessor GIỐNG BASELINE"""
    def __init__(self, target_frames=16, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.target_frames = target_frames
        self.mean = mean
        self.std = std
    
    def _downsample_frames(self, frames):
        """Downsample và RESIZE về 224x224 - GIỐNG BASELINE"""
        num_frames = frames.shape[0]
        
        # Downsample số lượng frames
        if num_frames == self.target_frames:
            frames_sampled = frames
        elif num_frames < self.target_frames:
            pad = self.target_frames - num_frames
            frames_sampled = torch.cat([frames, frames[-1:].repeat(pad, 1, 1, 1)], dim=0)
        else:
            idx = torch.linspace(0, num_frames - 1, self.target_frames).long()
            frames_sampled = frames[idx]
        
        # Resize về 224x224 nếu chưa đúng kích thước
        if frames_sampled.shape[1] != 224 or frames_sampled.shape[2] != 224:
            # (T, H, W, C) -> (T, C, H, W)
            frames_sampled = frames_sampled.permute(0, 3, 1, 2).float()
            frames_sampled = torch.nn.functional.interpolate(
                frames_sampled, 
                size=(224, 224), 
                mode='bilinear', 
                align_corners=False
            )
            # (T, C, H, W) -> (T, H, W, C)
            frames_sampled = frames_sampled.permute(0, 2, 3, 1).to(torch.uint8)
        
        return frames_sampled
    
    def _normalize(self, frames):
        """Normalize - GIỐNG BASELINE"""
        frames = frames.permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor(self.mean).view(1, 3, 1, 1)
        std = torch.tensor(self.std).view(1, 3, 1, 1)
        return (frames - mean) / std


def put_vietnamese_text_cv2(img, text, position, font_size=30, color=(0, 255, 0), thickness=2):
    """
    Vẽ text tiếng Việt lên ảnh OpenCV bằng PIL
    
    Args:
        img: ảnh OpenCV (BGR)
        text: text cần vẽ
        position: tuple (x, y)
        font_size: kích thước font
        color: màu (B, G, R) cho OpenCV
        thickness: độ dày viền text
    
    Returns:
        img: ảnh đã vẽ text
    """
    # Chuyển BGR -> RGB cho PIL
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # Load font (hỗ trợ cả Windows và Linux/Raspberry Pi)
    try:
        import platform
        is_windows = platform.system() == 'Windows'
        
        if is_windows:
            # Windows fonts
            for font_name in ['arial.ttf', 'times.ttf', 'verdana.ttf', 'tahoma.ttf']:
                try:
                    font_path = f"C:/Windows/Fonts/{font_name}"
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except:
                    continue
            else:
                font = ImageFont.load_default()
        else:
            # Linux/Raspberry Pi fonts
            for font_name in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
                            '/usr/share/fonts/truetype/freefont/FreeSans.ttf']:
                try:
                    if os.path.exists(font_name):
                        font = ImageFont.truetype(font_name, font_size)
                        break
                except:
                    continue
            else:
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


def run_realtime_inference(model_path='model.onnx',
                           label_mapping_path='label_mapping_english.pkl',
                           camera_id=0,
                           skip_frames=4,  # Tăng skip frames cho Pi (từ 2 lên 4)
                           show_top_k=3,
                           webcam_width=320,  # Giảm resolution cho Pi (từ 640 xuống 320)
                           webcam_height=240):  # Giảm resolution cho Pi (từ 480 xuống 240)
    """
    Chạy inference real-time từ webcam với model ONNX
    
    Args:
        model_path: đường dẫn đến file model .onnx
        label_mapping_path: đường dẫn đến file label_mapping.pkl
        camera_id: ID camera (0, 1, 2...)
        skip_frames: bỏ qua bao nhiêu frames giữa các lần predict (để tăng tốc)
        show_top_k: hiển thị top K predictions
    """
    
    print("="*70)
    print("🎥 NHẬN DẠNG NGÔN NGỮ KÝ HIỆU - REAL-TIME (ONNX)")
    print("="*70)
    
    # Kiểm tra onnxruntime
    if not ONNXRUNTIME_AVAILABLE:
        raise ImportError("❌ onnxruntime chưa được cài đặt. Cài đặt bằng: pip install onnxruntime")
    
    # Load ONNX model
    print("📦 Đang load ONNX model...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Không tìm thấy model: {model_path}")
    
    # Chọn execution provider (Raspberry Pi chỉ dùng CPU)
    providers = ['CPUExecutionProvider']
    # Kiểm tra xem có phải Raspberry Pi không (thường có 'arm' trong platform)
    import platform
    is_raspberry_pi = 'arm' in platform.machine().lower() or 'aarch64' in platform.machine().lower()
    
    if is_raspberry_pi:
        print("✓ Phát hiện Raspberry Pi - Sử dụng CPU execution provider")
        # Có thể thử dùng TensorRT nếu có, nhưng thường Pi chỉ dùng CPU
    elif DEVICE == 'cuda' and 'CUDAExecutionProvider' in ort.get_available_providers():
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        print("✓ Sử dụng CUDA execution provider")
    else:
        print("✓ Sử dụng CPU execution provider")
    
    onnx_session = ort.InferenceSession(model_path, providers=providers)
    
    # Lấy thông tin input/output
    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name
    input_shape = onnx_session.get_inputs()[0].shape
    
    print(f"✓ ONNX model loaded")
    print(f"  Input name: {input_name}, Shape: {input_shape}")
    print(f"  Output name: {output_name}")
    
    # Load label mapping
    if not os.path.exists(label_mapping_path):
        raise FileNotFoundError(f"❌ Không tìm thấy label mapping: {label_mapping_path}")
    
    with open(label_mapping_path, 'rb') as f:
        label_mapping = pickle.load(f)
    idx_to_label = {v: k for k, v in label_mapping.items()}
    print(f"✓ Loaded {len(idx_to_label)} classes\n")
    
    # Khởi tạo webcam
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"❌ Không thể mở camera {camera_id}")
        return
    
    # Set resolution (giảm để tăng FPS trên Pi)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, webcam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, webcam_height)
    cap.set(cv2.CAP_PROP_FPS, 15)  # Giảm FPS xuống 15 cho Pi (từ 30)
    
    # Tối ưu hóa cho Pi: giảm buffer size
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    print("✓ Webcam đã mở")
    print("\n" + "="*70)
    print("📋 HƯỚNG DẪN:")
    print("   • Thực hiện động tác trước camera")
    print("   • Đợi buffer đầy (16 frames) để có kết quả")
    print("   • Nhấn 'q' để thoát")
    print("   • Nhấn 'r' để reset buffer")
    print("   • Nhấn 's' để lưu ảnh hiện tại")
    print("="*70 + "\n")
    
    # Buffer để lưu frames (dùng deque để tự động xóa frame cũ)
    frame_buffer = deque(maxlen=TARGET_FRAMES)
    
    # Kết quả prediction
    predicted_labels = ["Đang chờ..."] * show_top_k
    confidences = [0.0] * show_top_k
    top_indices_list = []
    
    # Preprocessor
    preprocessor = VideoPreprocessor(target_frames=TARGET_FRAMES)
    
    # Threading cho inference
    inference_lock = threading.Lock()
    inference_running = False
    inference_count = [0]  # Dùng list để share giữa threads
    latest_results = {
        'labels': ["Đang chờ..."] * show_top_k,
        'confidences': [0.0] * show_top_k,
        'ready': False
    }
    
    def inference_worker():
        """Worker thread để chạy inference background"""
        nonlocal latest_results, inference_running
        
        while True:
            if len(frame_buffer) == TARGET_FRAMES and not inference_running:
                with inference_lock:
                    inference_running = True
                
                try:
                    # Chuyển buffer thành numpy array (tối ưu cho Pi)
                    frames_list = list(frame_buffer)
                    frames_array = np.stack(frames_list, axis=0)  # (T, H, W, C)
                    # Dùng dtype float32 thay vì float64 để tiết kiệm bộ nhớ
                    frames_tensor = torch.from_numpy(frames_array.astype(np.float32))
                    
                    # Preprocess
                    frames_sampled = preprocessor._downsample_frames(frames_tensor)
                    frames_normalized = preprocessor._normalize(frames_sampled)
                    # Chuyển sang numpy với dtype float32
                    frames_batch = frames_normalized.unsqueeze(0).numpy().astype(np.float32)  # (1, T, C, H, W)
                    
                    # ONNX inference
                    onnx_input = {input_name: frames_batch}
                    outputs = onnx_session.run([output_name], onnx_input)[0]
                    
                    # Tính probabilities và top k
                    probs = torch.softmax(torch.from_numpy(outputs), dim=1)
                    top_probs, top_indices = torch.topk(probs, k=min(show_top_k, NUM_CLASSES), dim=1)
                    
                    # Cập nhật kết quả
                    new_labels = []
                    new_confidences = []
                    for i in range(top_probs.shape[1]):
                        idx = top_indices[0, i].item()
                        prob = top_probs[0, i].item() * 100
                        new_labels.append(idx_to_label[idx])
                        new_confidences.append(prob)
                    
                    # Ghi kết quả top 1 vào file để TTS đọc (chỉ khi confidence > 50%)
                    if new_confidences[0] > 50.0:
                        prediction_file = 'latest_prediction.txt'
                        try:
                            with open(prediction_file, 'w', encoding='utf-8') as f:
                                f.write(new_labels[0])
                        except Exception as e:
                            print(f"⚠️  Không thể ghi file prediction: {e}")
                    
                    with inference_lock:
                        latest_results['labels'] = new_labels
                        latest_results['confidences'] = new_confidences
                        latest_results['ready'] = True
                        inference_count[0] += 1
                        inference_running = False
                except Exception as e:
                    print(f"❌ Lỗi inference: {e}")
                    import traceback
                    traceback.print_exc()
                    with inference_lock:
                        inference_running = False
                finally:
                    # Đợi một chút trước khi inference tiếp (tăng thời gian cho Pi)
                    time.sleep(0.2)  # Tăng từ 0.1 lên 0.2 cho Pi
            else:
                time.sleep(0.1)  # Tăng từ 0.05 lên 0.1 để giảm CPU usage trên Pi
    
    # Khởi động inference thread
    inference_thread = threading.Thread(target=inference_worker, daemon=True)
    inference_thread.start()
    
    # Counter để skip frames
    frame_counter = 0
    fps_counter = 0
    fps_start_time = cv2.getTickCount()
    current_fps = 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Không đọc được frame")
            break
        
        frame_counter += 1
        
        # Resize frame ngay lập tức để giảm bộ nhớ (quan trọng cho Pi)
        if frame.shape[1] != webcam_width or frame.shape[0] != webcam_height:
            frame = cv2.resize(frame, (webcam_width, webcam_height), interpolation=cv2.INTER_LINEAR)
        
        # Chuyển BGR -> RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Thêm vào buffer (chỉ thêm mỗi skip_frames frame để tăng tốc)
        if frame_counter % (skip_frames + 1) == 0:
            # Resize về 224x224 ngay để tiết kiệm bộ nhớ (quan trọng cho Pi)
            # Dùng INTER_AREA cho Pi (nhanh hơn INTER_LINEAR)
            frame_rgb_small = cv2.resize(frame_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            frame_buffer.append(frame_rgb_small)
        
        # Lấy kết quả mới nhất từ inference thread
        with inference_lock:
            if latest_results['ready']:
                predicted_labels = latest_results['labels'].copy()
                confidences = latest_results['confidences'].copy()
        
        # Tính FPS (tối ưu hơn)
        fps_counter += 1
        if fps_counter >= 10:
            fps_end_time = cv2.getTickCount()
            time_diff = (fps_end_time - fps_start_time) / cv2.getTickFrequency()
            if time_diff > 0:
                current_fps = fps_counter / time_diff
            fps_start_time = fps_end_time
            fps_counter = 0
        
        # Tạo display frame (không copy để tăng tốc)
        display_frame = frame
        
        # Vẽ background cho text (tối ưu: dùng rectangle trực tiếp)
        # Giảm kích thước text box cho Pi
        text_box_width = min(310, display_frame.shape[1] - 10)
        text_box_height = 50 + show_top_k * 25
        cv2.rectangle(display_frame, (10, 10), 
                     (10 + text_box_width, 10 + text_box_height), 
                     (0, 0, 0), -1)
        
        # Vẽ thông tin (tối ưu: chỉ vẽ khi cần)
        y_offset = 25
        # Dùng cv2.putText cho text đơn giản (nhanh hơn PIL)
        fps_text = f"FPS: {current_fps:.1f} | Buffer: {len(frame_buffer)}/{TARGET_FRAMES}"
        cv2.putText(display_frame, fps_text, (15, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)  # Giảm font size cho Pi
        
        y_offset += 25
        for i in range(show_top_k):
            color = (0, 255, 0) if i == 0 else (255, 255, 0) if i == 1 else (255, 165, 0)
            label_text = f"{i+1}. {predicted_labels[i]}: {confidences[i]:.1f}%"
            # Dùng PIL chỉ cho text tiếng Việt (giảm font size cho Pi)
            display_frame = put_vietnamese_text_cv2(
                display_frame,
                label_text,
                (15, y_offset),
                font_size=14 if i == 0 else 12,  # Giảm font size
                color=color
            )
            y_offset += 25  # Giảm khoảng cách
        
        # Vẽ hướng dẫn ở góc dưới (dùng cv2.putText cho nhanh, giảm size cho Pi)
        help_text = "Q: Thoat | R: Reset | S: Luu"
        cv2.putText(display_frame, help_text, (10, display_frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)  # Giảm font size
        
        # Vẽ thanh tiến trình buffer (giảm kích thước cho Pi)
        buffer_progress = len(frame_buffer) / TARGET_FRAMES
        bar_width = min(150, display_frame.shape[1] - 40)  # Giảm width
        bar_height = 15  # Giảm height
        bar_x = display_frame.shape[1] - bar_width - 10
        bar_y = 15
        
        cv2.rectangle(display_frame, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        cv2.rectangle(display_frame, (bar_x, bar_y), 
                     (bar_x + int(bar_width * buffer_progress), bar_y + bar_height), 
                     (0, 255, 0), -1)
        
        # Hiển thị
        cv2.imshow('Nhan dien ngon ngu ki hieu - Real-time', display_frame)
        
        # Xử lý phím
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n✓ Đang thoát...")
            break
        elif key == ord('r'):
            frame_buffer.clear()
            predicted_labels = ["Đang chờ..."] * show_top_k
            confidences = [0.0] * show_top_k
            print("✓ Buffer đã reset")
        elif key == ord('s'):
            # Lưu ảnh hiện tại
            filename = f"realtime_capture_{inference_count[0]}.jpg"
            cv2.imwrite(filename, display_frame)
            print(f"✓ Đã lưu ảnh: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"✓ Đã đóng webcam")
    print(f"✓ Tổng số lần inference: {inference_count[0]}")


if __name__ == "__main__":
    import platform
    # Phát hiện Raspberry Pi
    is_raspberry_pi = 'arm' in platform.machine().lower() or 'aarch64' in platform.machine().lower()
    
    if is_raspberry_pi:
        print("🍓 Phát hiện Raspberry Pi - Sử dụng cấu hình tối ưu cho Pi")
        # Cấu hình tối ưu cho Raspberry Pi
        run_realtime_inference(
            model_path='model.onnx',
            label_mapping_path='label_mapping_english.pkl',
            camera_id=0,
            skip_frames=4,  # Bỏ qua nhiều frames hơn để tăng tốc
            show_top_k=3,
            webcam_width=320,  # Resolution thấp hơn
            webcam_height=240
        )
    else:
        # Cấu hình cho máy tính thông thường
        run_realtime_inference(
            model_path='model.onnx',
            label_mapping_path='label_mapping_english.pkl',
            camera_id=0,
            skip_frames=2,
            show_top_k=3,
            webcam_width=640,
            webcam_height=480
        )

