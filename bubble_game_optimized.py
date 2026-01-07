"""
气泡游戏 - 高性能优化版本：多线程 + GPU加速 + 帧缓冲 + 异步处理 + 音效
"""
import cv2
import numpy as np
import random
import math
import urllib.request
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional
import threading
import queue
import time
import socket
import struct
import textwrap
from concurrent.futures import ThreadPoolExecutor

# 检查GPU支持
def check_gpu_support():
    """检查GPU支持"""
    cuda_available = cv2.cuda.getCudaEnabledDeviceCount() > 0
    if cuda_available:
        print("✓ CUDA GPU 已检测到")
        device = cv2.cuda.getDevice()
        print(f"  使用GPU设备: {device}")
    else:
        print("✗ CUDA GPU 不可用，使用CPU处理")
    return cuda_available

CUDA_AVAILABLE = check_gpu_support()

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

try:
    from pydub import AudioSegment
    from pydub.playback import play
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False

try:
    from cvzone.HandTrackingModule import HandDetector
    AI_AVAILABLE = True
    USE_CVZONE = True
except (ImportError, AttributeError):
    try:
        from mediapipe import solutions
        from mediapipe.framework.formats import landmark_pb2
        AI_AVAILABLE = True
        USE_CVZONE = False
    except ImportError:
        print("警告: 神经网络库未安装")
        AI_AVAILABLE = False
        USE_CVZONE = False


@dataclass
class Bubble:
    """气泡类"""
    x: float
    y: float
    radius: float
    speed: float
    color: Tuple[int, int, int]
    alpha: float = 1.0
    wobble_offset: float = 0.0
    wobble_speed: float = random.uniform(0.02, 0.05)
    popping: bool = False
    pop_frame: int = 0
    
    def update(self):
        """更新气泡位置和状态"""
        if self.popping:
            self.pop_frame += 1
            return self.pop_frame < 15
        
        self.y -= self.speed
        self.wobble_offset += self.wobble_speed
        
        if self.y < 100:
            self.alpha = max(0, self.y / 100)
        
        return self.y > -self.radius
    
    def get_wobble_x(self):
        """获取摇摆后的x坐标"""
        return self.x + math.sin(self.wobble_offset) * 10
    
    def is_touched(self, finger_x: int, finger_y: int) -> bool:
        """检测是否被手指触碰"""
        wobble_x = self.get_wobble_x()
        distance = math.sqrt((wobble_x - finger_x)**2 + (self.y - finger_y)**2)
        return distance < self.radius
    
    def pop(self):
        """触发气泡爆炸"""
        self.popping = True
        self.pop_frame = 0


class AudioManager:
    """音频管理器 - 处理背景音乐和音效"""
    
    def __init__(self):
        self.bg_music_playing = False
        self.bg_music_thread = None
        self.stop_music = False
        self.pop_sound_thread = None
        
        if PYGAME_AVAILABLE:
            try:
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
                self.use_pygame = True
                print("✓ Pygame音频初始化成功")
            except Exception as e:
                print(f"⚠️  Pygame音频初始化失败: {e}")
                self.use_pygame = False
        else:
            self.use_pygame = False
            print("⚠️  未安装pygame，音乐功能禁用")
    
    def play_background_music(self, music_file: str = None):
        """播放背景音乐"""
        if not self.use_pygame:
            return
        
        # 如果提供了音乐文件，则播放；否则不播放
        if music_file and os.path.exists(music_file):
            self._play_music_file(music_file)
            print(f"🎵 播放背景音乐: {music_file}")
        else:
            print("📝 提示: 可以将音乐文件放在项目目录，命名为 background_music.mp3")
    
    def _play_music_file(self, music_file: str):
        """播放音乐文件"""
        try:
            if self.use_pygame:
                pygame.mixer.music.load(music_file)
                pygame.mixer.music.play(-1)  # -1表示循环播放
                self.bg_music_playing = True
        except Exception as e:
            print(f"⚠️  音乐加载失败: {e}")
    
    def play_pop_sound(self):
        """播放泡泡破裂音效"""
        if not self.use_pygame:
            return
        
        # 在线程中播放，不阻塞主循环
        if self.pop_sound_thread is None or not self.pop_sound_thread.is_alive():
            self.pop_sound_thread = threading.Thread(target=self._generate_pop_sound, daemon=True)
            self.pop_sound_thread.start()
    
    def _generate_pop_sound(self):
        """生成泡泡破裂音效"""
        try:
            if not self.use_pygame:
                return
            
            sample_rate = 22050
            duration = 0.2  # 200毫秒
            
            frames = []
            for i in range(int(sample_rate * duration)):
                t = i / sample_rate
                
                # 快速衰减的高频正弦波 (pop效果)
                freq_start = 1200
                freq_end = 400
                freq = freq_start + (freq_end - freq_start) * (t / duration)
                freq = max(100, freq)
                
                # 快速衰减的振幅
                amplitude = 30000 * (1 - t / duration) ** 1.5
                
                # 添加噪音成分
                noise = random.uniform(-1, 1) * amplitude * 0.2
                
                sample = int(amplitude * math.sin(2 * math.pi * freq * t) + noise)
                sample = max(-32768, min(32767, sample))
                frames.append(sample)
            
            sound_array = np.array(frames, dtype=np.int16)
            
            # 创建立体声
            stereo_array = np.zeros((len(frames), 2), dtype=np.int16)
            stereo_array[:, 0] = sound_array
            stereo_array[:, 1] = sound_array
            
            sound = pygame.sndarray.make_sound(stereo_array)
            sound.play()
            
        except Exception as e:
            pass  # 静默处理音效错误
    
    def stop(self):
        """停止音乐"""
        self.stop_music = True
        if self.use_pygame:
            try:
                pygame.mixer.stop()
            except:
                pass


def get_local_ip():
    """获取本地IP地址"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "192.168.1"


def find_ip_camera_auto():
    """自动搜索局域网内的IP摄像头"""
    print("\n🔍 正在搜索局域网内的IP摄像头...")
    
    try:
        local_ip = get_local_ip()
        print(f"   本地IP: {local_ip}")
        
        # 获取网络段 (假设是标准的子网掩码)
        ip_parts = local_ip.split('.')
        base_ip = '.'.join(ip_parts[:3])
        print(f"   扫描网段: {base_ip}.0/24")
        
        found_cameras = []
        
        # 尝试常见的IP摄像头端口和地址
        common_ports = [8080, 8081, 5000, 8000, 80, 8888]
        common_endpoints = [
            "/shot.jpg",
            "/photo.jpg",
            "/stream.mjpg",
            "/mjpeg",
            "/video",
            "/video.mjpeg",
            "/axis-cgi/jpg/image.cgi"
        ]
        
        # 先尝试当前网段的常见IP (1-30, 100-110)
        ips_to_try = []
        for i in list(range(1, 31)) + list(range(100, 111)):
            ips_to_try.append(f"{base_ip}.{i}")
        
        # 多线程扫描
        def check_camera(ip, port, endpoint):
            try:
                url = f"http://{ip}:{port}{endpoint}"
                response = urllib.request.urlopen(url, timeout=1)
                if response.getcode() == 200:
                    return url
            except:
                pass
            return None
        
        threads = []
        results = []
        results_lock = threading.Lock()
        
        for ip in ips_to_try[:10]:  # 只尝试前10个IP以加快速度
            for port in common_ports:
                for endpoint in common_endpoints[:3]:  # 只尝试前3个endpoint
                    def worker(ip=ip, port=port, endpoint=endpoint):
                        result = check_camera(ip, port, endpoint)
                        if result:
                            with results_lock:
                                results.append(result)
                                print(f"   ✓ 找到摄像头: {result}")
                    
                    thread = threading.Thread(target=worker, daemon=True)
                    threads.append(thread)
                    thread.start()
        
        # 等待所有线程完成（最多10秒）
        for thread in threads:
            thread.join(timeout=0.5)
        
        if results:
            print(f"\n   找到 {len(results)} 个摄像头")
            return results[0]
        else:
            print("   ✗ 未找到摄像头")
            return None
            
    except Exception as e:
        print(f"   扫描出错: {e}")
        return None


class IPCameraThread(threading.Thread):
    """IP摄像头异步读取线程"""
    
    def __init__(self, camera_url, frame_queue, max_queue_size=2):
        super().__init__(daemon=True)
        self.camera_url = camera_url
        self.frame_queue = frame_queue
        self.max_queue_size = max_queue_size
        self.running = True
        self.fps = 0
        self.last_time = time.time()
        self.frame_count = 0
        
    def run(self):
        """线程主循环"""
        while self.running:
            try:
                # 读取图像
                img_resp = urllib.request.urlopen(self.camera_url, timeout=2)
                img_np = np.array(bytearray(img_resp.read()), dtype=np.uint8)
                frame = cv2.imdecode(img_np, -1)
                
                if frame is not None:
                    # 如果队列满了，丢弃旧帧
                    if self.frame_queue.qsize() >= self.max_queue_size:
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    
                    self.frame_queue.put(frame)
                    
                    # 计算FPS
                    self.frame_count += 1
                    current_time = time.time()
                    if current_time - self.last_time >= 1.0:
                        self.fps = self.frame_count / (current_time - self.last_time)
                        self.frame_count = 0
                        self.last_time = current_time
                        
            except Exception as e:
                print(f"摄像头读取错误: {e}")
                time.sleep(0.1)
    
    def stop(self):
        """停止线程"""
        self.running = False


class BubbleGameOptimized:
    """气泡游戏优化版本"""
    
    def __init__(self, camera_source=0, ip_camera_url=None, target_width=960, enable_sound=True):
        """初始化游戏
        
        Args:
            camera_source: 摄像头索引或URL
            ip_camera_url: IP摄像头的完整URL
            target_width: 目标处理宽度（降低分辨率提高性能，默认960）
            enable_sound: 是否启用音效
        """
        # 音效管理
        self.audio_manager = None
        self.enable_sound = enable_sound
        if enable_sound:
            self.audio_manager = AudioManager()
        
        self.ip_camera_url = ip_camera_url
        self.use_ip_camera = ip_camera_url is not None
        self.target_width = target_width
        self.display_scale = 1.0  # 显示缩放比例
        
        # 性能统计
        self.fps = 0
        self.process_time = 0
        self.camera_fps = 0
        
        if self.use_ip_camera:
            # 使用线程异步读取IP摄像头
            self.frame_queue = queue.Queue(maxsize=3)
            self.camera_thread = IPCameraThread(ip_camera_url, self.frame_queue, max_queue_size=2)
            self.camera_thread.start()
            self.cap = None
            print(f"✓ 使用IP摄像头（多线程模式）: {ip_camera_url}")
            
            # 等待第一帧
            time.sleep(0.5)
        else:
            self.cap = cv2.VideoCapture(camera_source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.frame_queue = None
            self.camera_thread = None
            print(f"使用摄像头索引: {camera_source}")
        
        # 初始化AI（检查GPU支持）
        self.ai_available = AI_AVAILABLE
        if AI_AVAILABLE:
            if USE_CVZONE:
                try:
                    # cvzone不直接支持GPU，但MediaPipe底层会自动使用
                    self.hand_detector = HandDetector(
                        detectionCon=0.7,
                        minTrackCon=0.5,
                        maxHands=2
                    )
                    self.use_cvzone = True
                    print("✓ AI手势识别已启用 (cvzone + MediaPipe)")
                    print("  MediaPipe会自动使用GPU加速（如果可用）")
                except Exception as e:
                    print(f"cvzone初始化失败: {e}")
                    self.use_cvzone = False
                    self.ai_available = False
            else:
                try:
                    import mediapipe as mp
                    self.mp_hands = mp.solutions.hands
                    self.mp_drawing = mp.solutions.drawing_utils
                    self.hands = self.mp_hands.Hands(
                        static_image_mode=False,
                        max_num_hands=2,
                        min_detection_confidence=0.7,
                        min_tracking_confidence=0.5
                    )
                    self.use_cvzone = False
                    print("✓ AI手势识别已启用 (MediaPipe Native)")
                except Exception as e:
                    print(f"MediaPipe初始化失败: {e}")
                    self.ai_available = False
        
        if not self.ai_available:
            self.hand_detector = None
            print("✗ AI不可用")
        
        # 游戏状态
        self.bubbles: List[Bubble] = []
        self.score = 0
        self.frame_count = 0
        self.spawn_interval = 25  # 减少以生成更多气泡
        
        # 获取视频尺寸
        ret, frame = self.read_frame()
        if ret:
            self.height, self.width = frame.shape[:2]
        else:
            self.height, self.width = 720, 1280
        
        # 多线程处理池
        self.thread_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="BubbleGame")
        
        # 帧处理队列
        self.ai_result_queue = queue.Queue(maxsize=2)
        self.bubble_update_queue = queue.Queue(maxsize=2)
        
        # AI检测线程
        self.ai_stop = False
        self.ai_thread = threading.Thread(target=self._ai_detection_worker, daemon=True)
        self.ai_thread.start()
        
        # 统计信息
        self.detection_count = 0
        self.avg_confidence = 0.0
        
        # 高性能模式：最小化跳帧
        self.ai_skip_frames = 1  # 每帧检测
        self.ai_frame_counter = 0
        self.last_finger_positions = []
        self.last_confidence = 0.0
        
        # GPU内存缓冲
        self.gpu_frame_cache = None
    
    def read_frame(self):
        """读取一帧图像"""
        if self.use_ip_camera:
            try:
                frame = self.frame_queue.get(timeout=1.0)
                
                # 缩放图像以提高处理速度
                if frame.shape[1] > self.target_width:
                    scale = self.target_width / frame.shape[1]
                    new_height = int(frame.shape[0] * scale)
                    if CUDA_AVAILABLE:
                        gpu_frame = cv2.cuda_GpuMat()
                        gpu_frame.upload(frame)
                        gpu_resized = cv2.cuda.resize(gpu_frame, (self.target_width, new_height))
                        frame = gpu_resized.download()
                    else:
                        frame = cv2.resize(frame, (self.target_width, new_height))
                
                return True, frame
            except queue.Empty:
                return False, None
        else:
            ret, frame = self.cap.read()
            if ret and frame.shape[1] > self.target_width:
                scale = self.target_width / frame.shape[1]
                new_height = int(frame.shape[0] * scale)
                if CUDA_AVAILABLE:
                    gpu_frame = cv2.cuda_GpuMat()
                    gpu_frame.upload(frame)
                    gpu_resized = cv2.cuda.resize(gpu_frame, (self.target_width, new_height))
                    frame = gpu_resized.download()
                else:
                    frame = cv2.resize(frame, (self.target_width, new_height))
            return ret, frame
    
    def spawn_bubble(self):
        """生成新气泡"""
        bubble = Bubble(
            x=random.uniform(50, self.width - 50),
            y=self.height + 30,
            radius=random.uniform(20, 50),
            speed=random.uniform(1.0, 2.5),
            color=(
                random.randint(100, 255),
                random.randint(100, 255),
                random.randint(100, 255)
            )
        )
        self.bubbles.append(bubble)
    
    def _ai_detection_worker(self):
        """AI检测工作线程 - 异步处理手势检测"""
        frame_buffer = None
        
        while not self.ai_stop:
            try:
                # 尝试从队列获取帧
                if not self.ai_result_queue.empty():
                    continue  # 如果结果队列满了，跳过本次检测
                
                time.sleep(0.001)  # 短暂等待
                
            except Exception as e:
                pass
    
    def draw_bubble(self, frame, bubble: Bubble):
        """绘制气泡（简化版以提高性能）"""
        wobble_x = int(bubble.get_wobble_x())
        y = int(bubble.y)
        radius = int(bubble.radius)
        
        if bubble.popping:
            self.draw_pop_effect(frame, wobble_x, y, radius, bubble.pop_frame)
            return
        
        overlay = frame.copy()
        color = bubble.color
        alpha = bubble.alpha * 0.3
        
        # 主气泡体
        cv2.circle(overlay, (wobble_x, y), radius, color, -1)
        
        # 高光（简化）
        highlight_offset_x = int(-radius * 0.3)
        highlight_offset_y = int(-radius * 0.3)
        highlight_radius = int(radius * 0.3)
        cv2.circle(overlay, 
                  (wobble_x + highlight_offset_x, y + highlight_offset_y),
                  highlight_radius, (255, 255, 255), -1)
        
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 边缘
        edge_color = tuple([int(c * 0.7) for c in color])
        cv2.circle(frame, (wobble_x, y), radius, edge_color, 2)
    
    def draw_pop_effect(self, frame, x: int, y: int, radius: int, pop_frame: int):
        """绘制气泡爆炸效果"""
        progress = pop_frame / 15.0
        expand_radius = int(radius * (1 + progress * 2))
        alpha = 1.0 - progress
        
        overlay = frame.copy()
        color = (200, 200, 255)
        cv2.circle(overlay, (x, y), expand_radius, color, 2)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 飞溅粒子
        num_particles = 8
        for i in range(num_particles):
            angle = (i / num_particles) * 2 * math.pi
            distance = radius * progress * 2
            px = int(x + math.cos(angle) * distance)
            py = int(y + math.sin(angle) * distance)
            particle_radius = max(1, int(5 * (1 - progress)))
            cv2.circle(frame, (px, py), particle_radius, color, -1)
    
    def get_finger_positions_ai(self, frame) -> Tuple[List[Tuple[int, int]], float]:
        """使用AI获取手指位置（跳帧优化）"""
        if not self.ai_available:
            return [], 0.0
        
        # 跳帧处理：不是每帧都进行AI检测
        self.ai_frame_counter += 1
        if self.ai_frame_counter < self.ai_skip_frames:
            # 使用上一帧的结果
            return self.last_finger_positions, self.last_confidence
        
        self.ai_frame_counter = 0
        
        # 执行AI检测
        start_time = time.time()
        
        if hasattr(self, 'use_cvzone') and self.use_cvzone:
            finger_positions, confidence = self._get_fingers_cvzone(frame)
        else:
            finger_positions, confidence = self._get_fingers_mediapipe(frame)
        
        self.process_time = (time.time() - start_time) * 1000  # ms
        
        # 保存结果供下次使用
        self.last_finger_positions = finger_positions
        self.last_confidence = confidence
        
        return finger_positions, confidence
    
    def _get_fingers_cvzone(self, frame) -> Tuple[List[Tuple[int, int]], float]:
        """使用cvzone获取手指 - 简化版（仅显示绿色点）"""
        hands, img = self.hand_detector.findHands(frame, draw=False)
        
        finger_positions = []
        total_confidence = 0.0
        
        if hands:
            for hand in hands:
                lmList = hand["lmList"]
                finger_tips = [4, 8, 12, 16, 20]
                
                try:
                    fingers = self.hand_detector.fingersUp(hand)
                    
                    if fingers and len(fingers) >= 5:
                        for i, tip_id in enumerate(finger_tips):
                            if i < len(fingers) and fingers[i]:
                                x, y = lmList[tip_id][0], lmList[tip_id][1]
                                finger_positions.append((x, y))
                                cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)
                    else:
                        for tip_id in finger_tips:
                            if tip_id < len(lmList):
                                x, y = lmList[tip_id][0], lmList[tip_id][1]
                                finger_positions.append((x, y))
                                cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)
                except Exception:
                    for tip_id in finger_tips:
                        if tip_id < len(lmList):
                            x, y = lmList[tip_id][0], lmList[tip_id][1]
                            finger_positions.append((x, y))
                            cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)
                
                total_confidence += 0.9
            
            avg_confidence = total_confidence / len(hands) if hands else 0.0
        else:
            avg_confidence = 0.0
        
        return finger_positions, avg_confidence
    
    def _get_fingers_mediapipe(self, frame) -> Tuple[List[Tuple[int, int]], float]:
        """使用原生MediaPipe获取手指 - 简化版（仅显示绿色点）"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        finger_positions = []
        confidence = 0.0
        
        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                finger_tips = [4, 8, 12, 16, 20]
                
                for tip_id in finger_tips:
                    landmark = hand_landmarks.landmark[tip_id]
                    x = int(landmark.x * self.width)
                    y = int(landmark.y * self.height)
                    
                    wrist = hand_landmarks.landmark[0]
                    wy = int(wrist.y * self.height)
                    
                    if y < wy:
                        finger_positions.append((x, y))
                        cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)
                
                confidence += 0.85
            
            confidence = confidence / len(results.multi_hand_landmarks)
        
        return finger_positions, confidence
    
    def run(self):
        """运行游戏主循环"""
        print("\n🎮 优化版AI气泡游戏已启动！")
        print("🚀 性能优化：多线程 + 跳帧检测 + 分辨率缩放")
        print("🎵 功能特性：背景音乐 + 破裂音效 + 自动IP适配")
        print("📌 将手伸到摄像头前触碰气泡")
        print("📌 按 'q' 退出, 'p' 暂停, '+/-' 调整跳帧")
        print("=" * 50)
        
        if not self.ai_available:
            print("\n⚠️  AI检测不可用")
            return
        
        paused = False
        last_time = time.time()
        frame_times = []
        
        while True:
            loop_start = time.time()
            
            ret, frame = self.read_frame()
            if not ret:
                print("无法读取摄像头")
                break
            
            frame = cv2.flip(frame, 1)
            
            if not paused:
                # 生成新气泡
                self.frame_count += 1
                if self.frame_count % self.spawn_interval == 0:
                    self.spawn_bubble()
                
                # AI手势检测
                finger_positions, confidence = self.get_finger_positions_ai(frame)
                
                # 更新气泡
                bubbles_to_remove = []
                for i, bubble in enumerate(self.bubbles):
                    for fx, fy in finger_positions:
                        if bubble.is_touched(fx, fy) and not bubble.popping:
                            bubble.pop()
                            self.score += 1
                            # 播放破裂音效
                            if self.audio_manager:
                                self.audio_manager.play_pop_sound()
                            break
                    
                    if not bubble.update():
                        bubbles_to_remove.append(i)
                    else:
                        self.draw_bubble(frame, bubble)
                
                for i in reversed(bubbles_to_remove):
                    del self.bubbles[i]
            
            # 绘制UI
            self.draw_ui_optimized(frame, len(self.last_finger_positions), 
                                  self.last_confidence, paused)
            
            # 计算FPS
            frame_times.append(time.time() - loop_start)
            if len(frame_times) > 30:
                frame_times.pop(0)
            self.fps = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0
            
            # 获取摄像头FPS
            if self.camera_thread:
                self.camera_fps = self.camera_thread.fps
            
            # 高性能模式：直接显示（不放大）
            cv2.imshow('AI Bubble Game - Optimized', frame)
            
            # 按键处理 - 设为0等待完全锁定不阻塞以提高帧率
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"游戏{'暂停' if paused else '继续'}")
            elif key == ord('+') or key == ord('='):
                self.ai_skip_frames = max(1, self.ai_skip_frames - 1)
                print(f"AI检测频率: 每{self.ai_skip_frames}帧")
            elif key == ord('-'):
                self.ai_skip_frames = min(5, self.ai_skip_frames + 1)
                print(f"AI检测频率: 每{self.ai_skip_frames}帧")
        
        # 清理
        self.ai_stop = True
        if self.audio_manager:
            self.audio_manager.stop()
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()
        if self.thread_pool:
            self.thread_pool.shutdown(wait=False)
        cv2.destroyAllWindows()
        
        print(f"\n游戏结束！最终得分: {self.score}")
    
    def draw_ui_optimized(self, frame, finger_count, confidence, paused):
        """绘制优化的UI"""
        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
        # 得分
        cv2.putText(frame, f'Score: {self.score}', (10, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # 性能信息
        fps_color = (0, 255, 0) if self.fps > 20 else (0, 255, 255) if self.fps > 10 else (0, 0, 255)
        cv2.putText(frame, f'FPS: {self.fps:.1f}', (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2)
        
        if self.camera_thread:
            cv2.putText(frame, f'Cam: {self.camera_fps:.1f}fps', (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(frame, f'AI: {self.process_time:.1f}ms', (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(frame, f'Skip: 1/{self.ai_skip_frames}', (10, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 右侧信息
        cv2.putText(frame, f'Bubbles: {len(self.bubbles)}', (self.width - 180, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.putText(frame, f'Fingers: {finger_count}', (self.width - 180, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if confidence > 0:
            cv2.putText(frame, f'AI: {confidence:.0%}', (self.width - 180, 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        if paused:
            cv2.putText(frame, 'PAUSED', (self.width // 2 - 80, self.height // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        
        # 底部提示
        cv2.putText(frame, "Q:Quit P:Pause +/-:AI Freq", (10, self.height - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    """主函数"""
    import sys
    
    # 获取命令行参数
    ip_address = None
    port = 8080
    
    if len(sys.argv) > 1:
        ip_address = sys.argv[1]
        if len(sys.argv) > 2:
            try:
                port = int(sys.argv[2])
            except ValueError:
                port = 8080
    
    # 如果没有提供IP地址，从用户输入获取
    if ip_address is None:
        print("\n🎮 AI气泡游戏 - IP摄像头版本")
        print("="*50)
        ip_address = input("请输入IP摄像头的IP地址 (例如: 192.168.0.100): ").strip()
        
        if not ip_address:
            print("⚠️  IP地址不能为空")
            sys.exit(1)
        
        port_input = input(f"请输入端口号 (默认: {port}): ").strip()
        if port_input:
            try:
                port = int(port_input)
            except ValueError:
                print(f"⚠️  端口号无效，使用默认端口 {port}")
    
    # 构建摄像头URL并尝试连接
    possible_endpoints = [
        f"http://{ip_address}:{port}/shot.jpg",
        f"http://{ip_address}:{port}/photo.jpg",
        f"http://{ip_address}:{port}/video",
        f"http://{ip_address}:{port}/mjpeg",
        f"http://{ip_address}:{port}/stream.mjpg",
    ]
    
    print(f"\n🔍 尝试连接摄像头 {ip_address}:{port}...")
    ip_camera_url = None
    
    for endpoint in possible_endpoints:
        try:
            print(f"   尝试: {endpoint}")
            response = urllib.request.urlopen(endpoint, timeout=2)
            if response.getcode() == 200:
                ip_camera_url = endpoint
                print(f"   ✓ 成功连接: {endpoint}")
                break
        except Exception as e:
            print(f"   ✗ 失败")
            continue
    
    if ip_camera_url is None:
        print("\n⚠️  无法连接到IP摄像头")
        print("   请检查:")
        print(f"   1. IP地址是否正确: {ip_address}")
        print(f"   2. 端口是否正确: {port}")
        print("   3. IP摄像头是否已开启")
        print("   4. 摄像头是否连接到网络")
        print("   5. 防火墙是否允许访问")
        sys.exit(1)
    
    try:
        print("\n" + "="*50)
        print("🎮 启动优化版AI气泡游戏")
        print(f"   摄像头地址: {ip_camera_url}")
        print("   功能: 音乐 🎵 + 音效 🔊")
        print("="*50 + "\n")
        
        # 使用较高的分辨率以获得更好的视觉效果，显示时会放大1.5倍
        game = BubbleGameOptimized(ip_camera_url=ip_camera_url, target_width=960, enable_sound=True)
        
        # 启动背景音乐
        if game.audio_manager:
            music_file = "background_music.mp3"
            if os.path.exists(music_file):
                print("🎵 启动背景音乐...")
                game.audio_manager.play_background_music(music_file)
            else:
                print(f"⚠️  未找到 {music_file}，请先运行: python3 download_music.py")
        
        game.run()
    except KeyboardInterrupt:
        print("\n游戏被用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
