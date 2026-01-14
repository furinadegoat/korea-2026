import os
import sys
import time
import threading
import speech_recognition as sr
from gtts import gTTS
import pygame

# Thử import thư viện dịch
try:
    from googletrans import Translator
    translator = Translator()
    USE_TRANSLATION = True
    print("✓ Sử dụng googletrans cho dịch thuật", file=sys.stdout, flush=True)
except ImportError:
    try:
        from deep_translator import GoogleTranslator
        translator = GoogleTranslator(source='en', target='vi')
        USE_TRANSLATION = True
        print("✓ Sử dụng deep-translator cho dịch thuật", file=sys.stdout, flush=True)
    except ImportError:
        USE_TRANSLATION = False
        translator = None
        print("⚠️  Chưa cài đặt thư viện dịch. TTS sẽ phát âm tiếng Anh trực tiếp.", file=sys.stdout, flush=True)
        print("   Cài đặt: pip install googletrans==4.0.0rc1 hoặc pip install deep-translator", file=sys.stdout, flush=True)

# --- CHẶN HOÀN TOÀN LỖI HỆ THỐNG (ALSA/JACK) ---
def suppress_errors():
    fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(fd, 2) # Chuyển hướng stderr (2) vào dev/null

# Gọi hàm chặn lỗi ngay lập tức
suppress_errors()

# Đảm bảo stdout không bị chặn
sys.stdout = sys.__stdout__

# --- KHỞI TẠO ÂM THANH ---
pygame.mixer.init()

# --- FILE SHARED ĐỂ GIAO TIẾP VỚI REALTIME_SIGN_LANGUAGE.PY ---
PREDICTION_FILE = 'latest_prediction.txt'  # File để realtime_sign_language.py ghi kết quả

def translate_english_to_vietnamese(text):
    """
    Dịch text tiếng Anh sang tiếng Việt
    Luôn cố gắng dịch nếu text có vẻ là tiếng Anh
    """
    if not USE_TRANSLATION or translator is None:
        print(f"⚠️  Không có thư viện dịch, sẽ phát âm tiếng Anh: '{text}'", file=sys.stdout, flush=True)
        return text
    
    if not text or not text.strip():
        return text
    
    try:
        # Kiểm tra xem text có phải tiếng Việt không
        # Tiếng Việt thường có các ký tự có dấu: á, à, ả, ã, ạ, ă, ắ, ằ, ẳ, ẵ, ặ, â, ấ, ầ, ẩ, ẫ, ậ, đ, é, è, ẻ, ẽ, ẹ, ê, ế, ề, ể, ễ, ệ, í, ì, ỉ, ĩ, ị, ó, ò, ỏ, õ, ọ, ô, ố, ồ, ổ, ỗ, ộ, ơ, ớ, ờ, ở, ỡ, ợ, ú, ù, ủ, ũ, ụ, ư, ứ, ừ, ử, ữ, ự, ý, ỳ, ỷ, ỹ, ỵ
        vietnamese_chars = set('áàảãạăắằẳẵặâấầẩẫậđéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ')
        has_vietnamese = any(char in vietnamese_chars for char in text)
        
        if has_vietnamese:
            # Đã là tiếng Việt, không cần dịch
            print(f"   (Text đã là tiếng Việt: '{text}')", file=sys.stdout, flush=True)
            return text
        
        # Text có vẻ là tiếng Anh, dịch sang tiếng Việt
        print(f"   (Đang dịch từ tiếng Anh: '{text}')", file=sys.stdout, flush=True)
        
        if 'googletrans' in str(type(translator)):
            result = translator.translate(text, src='en', dest='vi')
            translated = result.text
        else:
            # deep-translator
            translated = translator.translate(text)
        
        print(f"   ✓ Dịch thành: '{translated}'", file=sys.stdout, flush=True)
        return translated
    except Exception as e:
        print(f"⚠️  Lỗi dịch '{text}': {e}, dùng text gốc", file=sys.stdout, flush=True)
        return text

def speak(text):
    """
    TTS: Text-to-Speech - Phát âm text bằng giọng nói
    Tự động dịch từ tiếng Anh sang tiếng Việt nếu cần
    """
    # Dịch từ tiếng Anh sang tiếng Việt trước khi phát âm
    text_vietnamese = translate_english_to_vietnamese(text)
    
    print(f"Bot (TTS): {text_vietnamese}")
    try:
        tts = gTTS(text_vietnamese, lang='vi')
        filename = 'text.mp3'
        
        # Giải phóng file cũ nếu đang chơi
        try:
            pygame.mixer.music.unload()
        except:
            pass
        
        # Xóa file cũ nếu tồn tại (trước khi tạo mới)
        if os.path.exists(filename):
            try: 
                os.remove(filename)
            except: 
                pass

        # Tạo file mới
        tts.save(filename)
        
        # Đợi một chút để đảm bảo file đã được ghi xong
        time.sleep(0.1)
        
        # Kiểm tra file có tồn tại trước khi load
        if os.path.exists(filename):
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            pygame.mixer.music.unload()
            
            # Xóa file sau khi phát xong
            try:
                os.remove(filename)
            except:
                pass
        else:
            print(f"⚠️  Không thể tạo file {filename}", file=sys.stdout, flush=True)
    except Exception as e:
        print(f"⚠️  Lỗi TTS: {e}", file=sys.stdout, flush=True)

def get_audio():
    """
    STT: Speech-to-Text - Nhận diện giọng nói từ microphone
    """
    r = sr.Recognizer()
    
    # Thử các device index khác nhau
    device_indices = [3, None, 0, 1, 2]  # Thử device_index=3 trước, sau đó mặc định
    
    for device_idx in device_indices:
        source = None
        try:
            # Tạo microphone với device index
            if device_idx is not None:
                source = sr.Microphone(device_index=device_idx)
            else:
                source = sr.Microphone()
            
            # Kiểm tra source có hợp lệ không
            if source is None:
                continue
                
            with source:
                # Tăng độ nhạy: rút ngắn thời gian lọc nhiễu xuống 0.5s
                r.adjust_for_ambient_noise(source, duration=0.5)
                print("\nTôi (STT - đang nghe): ", end='', flush=True)
                
                # Chờ người dùng nói trong tối đa 5 giây
                audio = r.listen(source, timeout=5, phrase_time_limit=5)
                
                try:
                    text = r.recognize_google(audio, language="vi-VN")
                    print(text)
                    return text
                except sr.UnknownValueError:
                    print("...")
                    return 0
                except sr.RequestError:
                    print("Lỗi mạng (Google API)")
                    return 0
                    
        except Exception as e:
            # Nếu chưa thử hết các device, tiếp tục thử
            if device_idx != device_indices[-1]:
                continue
            # Đã thử hết, chỉ in lỗi một lần
            if device_idx == device_indices[0]:  # Chỉ in lỗi lần đầu
                print(f"\n⚠️  Không tìm thấy microphone (đang thử các device khác...)")
            return 0
    
    return 0

def get_text():
    """
    Lấy text từ giọng nói, thử tối đa 3 lần
    """
    for i in range(3):
        text = get_audio()
        if text and text != 0:
            return text.lower()
    return 0

# --- TTS THREAD: ĐỌC KẾT QUẢ TỪ REALTIME_SIGN_LANGUAGE.PY ---
def tts_worker():
    """
    Worker thread để đọc kết quả từ realtime_sign_language.py và phát TTS
    Đọc từ file PREDICTION_FILE mỗi khi có kết quả mới
    """
    last_prediction = None
    last_modified = 0
    
    while True:
        try:
            # Kiểm tra file có tồn tại và có thay đổi không
            if os.path.exists(PREDICTION_FILE):
                current_modified = os.path.getmtime(PREDICTION_FILE)
                
                # Nếu file mới được cập nhật
                if current_modified > last_modified:
                    with open(PREDICTION_FILE, 'r', encoding='utf-8') as f:
                        prediction_text = f.read().strip()
                    
                    # Chỉ phát TTS nếu có text và khác với lần trước
                    if prediction_text and prediction_text != last_prediction:
                        print(f"\n📢 TTS: Phát âm kết quả nhận diện: '{prediction_text}'", file=sys.stdout, flush=True)
                        speak(prediction_text)
                        last_prediction = prediction_text
                    
                    last_modified = current_modified
            
            # Đợi một chút trước khi kiểm tra lại
            time.sleep(0.5)  # Kiểm tra mỗi 0.5 giây
            
        except Exception as e:
            print(f"⚠️  Lỗi trong TTS worker: {e}", file=sys.stdout, flush=True)
            time.sleep(1)

# --- CHƯƠNG TRÌNH CHÍNH ---
print("="*70, file=sys.stdout, flush=True)
print("🎤 HỆ THỐNG TTS (STT TẠM TẮT)", file=sys.stdout, flush=True)
print("="*70, file=sys.stdout, flush=True)
# print("📝 STT: Nhận diện giọng nói và ghi lại thành văn bản", file=sys.stdout, flush=True)  # TẠM TẮT STT
print("📢 TTS: Phát âm kết quả từ pc_test.py", file=sys.stdout, flush=True)
print(f"📄 File giao tiếp: {PREDICTION_FILE}", file=sys.stdout, flush=True)
print("="*70, file=sys.stdout, flush=True)

# Khởi động TTS worker thread
tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()
print("✓ TTS worker thread đã khởi động", file=sys.stdout, flush=True)

speak("Hệ thống TTS đã sẵn sàng.")

try:
    # TẠM TẮT STT - CHỈ CHẠY TTS
    print("⏳ Đang chờ kết quả nhận diện từ pc_test.py...", file=sys.stdout, flush=True)
    print("   (Nhấn Ctrl+C để thoát)", file=sys.stdout, flush=True)
    
    while True:
        # STT: Nhận diện giọng nói và ghi lại thành text
        # TẠM TẮT STT
        # text_cmd = get_text()
        # 
        # if text_cmd == 0:
        #     continue
        # 
        # # Ghi lại text đã nhận diện
        # print(f"\n📝 STT ghi lại: '{text_cmd}'", file=sys.stdout, flush=True)
        # 
        # # Lưu vào file log (tùy chọn)
        # try:
        #     with open('stt_log.txt', 'a', encoding='utf-8') as f:
        #         timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        #         f.write(f"[{timestamp}] {text_cmd}\n")
        # except:
        #     pass
        
        # Chỉ chờ TTS worker hoạt động
        time.sleep(1)
            
except KeyboardInterrupt:
    print("\nKết thúc chương trình.", file=sys.stdout, flush=True)
finally:
    pygame.mixer.quit()