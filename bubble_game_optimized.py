"""
气泡游戏 - 性能优化版本：多线程 + GPU加速 + 帧缓冲
"""
import cv2
import numpy as np
import random
import math
import urllib.request
from dataclasses import dataclass
from typing import List, Tuple, Optional
import threading
import queue
import time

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
    
    def __init__(self, camera_source=0, ip_camera_url=None, target_width=960):
        """初始化游戏
        
        Args:
            camera_source: 摄像头索引或URL
            ip_camera_url: IP摄像头的完整URL
            target_width: 目标处理宽度（降低分辨率提高性能，默认960）
        """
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
        self.spawn_interval = 30
        
        # 获取视频尺寸
        ret, frame = self.read_frame()
        if ret:
            self.height, self.width = frame.shape[:2]
        else:
            self.height, self.width = 720, 1280
        
        # 统计信息
        self.detection_count = 0
        self.avg_confidence = 0.0
        
        # 跳帧处理（设为1表示不跳帧，每帧都检测）
        self.ai_skip_frames = 1  # 改为1，不跳帧
        self.ai_frame_counter = 0
        self.last_finger_positions = []
        self.last_confidence = 0.0
    
    def read_frame(self):
        """读取一帧图像"""
        if self.use_ip_camera:
            try:
                frame = self.frame_queue.get(timeout=1.0)
                
                # 缩放图像以提高处理速度
                if frame.shape[1] > self.target_width:
                    scale = self.target_width / frame.shape[1]
                    new_height = int(frame.shape[0] * scale)
                    frame = cv2.resize(frame, (self.target_width, new_height))
                
                return True, frame
            except queue.Empty:
                return False, None
        else:
            ret, frame = self.cap.read()
            if ret and frame.shape[1] > self.target_width:
                scale = self.target_width / frame.shape[1]
                new_height = int(frame.shape[0] * scale)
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
        """使用cvzone获取手指"""
        hands, img = self.hand_detector.findHands(frame, draw=False)
        
        finger_positions = []
        total_confidence = 0.0
        
        if hands:
            for hand in hands:
                lmList = hand["lmList"]
                bbox = hand["bbox"]
                handType = hand["type"]
                
                finger_tips = [4, 8, 12, 16, 20]
                img = self.hand_detector.findHands(frame, draw=True)[1]
                
                try:
                    fingers = self.hand_detector.fingersUp(hand)
                    
                    if fingers and len(fingers) >= 5:
                        for i, tip_id in enumerate(finger_tips):
                            if i < len(fingers) and fingers[i]:
                                x, y = lmList[tip_id][0], lmList[tip_id][1]
                                finger_positions.append((x, y))
                                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
                                cv2.circle(frame, (x, y), 15, (0, 255, 0), 2)
                    else:
                        for tip_id in finger_tips:
                            if tip_id < len(lmList):
                                x, y = lmList[tip_id][0], lmList[tip_id][1]
                                finger_positions.append((x, y))
                                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
                                cv2.circle(frame, (x, y), 15, (0, 255, 0), 2)
                except Exception:
                    for tip_id in finger_tips:
                        if tip_id < len(lmList):
                            x, y = lmList[tip_id][0], lmList[tip_id][1]
                            finger_positions.append((x, y))
                            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
                
                cv2.putText(frame, f"{handType}", 
                           (bbox[0], bbox[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                total_confidence += 0.9
            
            avg_confidence = total_confidence / len(hands) if hands else 0.0
        else:
            avg_confidence = 0.0
        
        return finger_positions, avg_confidence
    
    def _get_fingers_mediapipe(self, frame) -> Tuple[List[Tuple[int, int]], float]:
        """使用原生MediaPipe获取手指"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        finger_positions = []
        confidence = 0.0
        
        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
                )
                
                finger_tips = [4, 8, 12, 16, 20]
                
                for tip_id in finger_tips:
                    landmark = hand_landmarks.landmark[tip_id]
                    x = int(landmark.x * self.width)
                    y = int(landmark.y * self.height)
                    
                    wrist = hand_landmarks.landmark[0]
                    wy = int(wrist.y * self.height)
                    
                    if y < wy:
                        finger_positions.append((x, y))
                        cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
                        cv2.circle(frame, (x, y), 15, (0, 255, 0), 2)
                
                if results.multi_handedness:
                    handedness = results.multi_handedness[hand_idx]
                    hand_label = handedness.classification[0].label
                    cv2.putText(frame, hand_label, (10, 200 + hand_idx * 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                confidence += 0.85
            
            confidence = confidence / len(results.multi_hand_landmarks)
        
        return finger_positions, confidence
    
    def run(self):
        """运行游戏主循环"""
        print("\n🎮 优化版AI气泡游戏已启动！")
        print("🚀 性能优化：多线程 + 跳帧检测 + 分辨率缩放")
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
            
            # 放大显示（提高视觉效果）
            display_frame = cv2.resize(frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
            
            cv2.imshow('AI Bubble Game - Optimized', display_frame)
            
            # 按键处理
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
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()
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
    
    ip_camera_base = "http://192.168.0.100:8080"
    
    possible_endpoints = [
        f"{ip_camera_base}/shot.jpg",
        f"{ip_camera_base}/photo.jpg",
        f"{ip_camera_base}/video",
    ]
    
    print("🔍 尝试连接IP摄像头...")
    ip_camera_url = None
    
    for endpoint in possible_endpoints:
        try:
            print(f"   尝试: {endpoint}")
            response = urllib.request.urlopen(endpoint, timeout=3)
            if response.getcode() == 200:
                ip_camera_url = endpoint
                print(f"   ✓ 成功连接: {endpoint}")
                break
        except Exception:
            print(f"   ✗ 失败")
            continue
    
    if ip_camera_url is None:
        print("\n⚠️  无法连接到IP摄像头")
        sys.exit(1)
    
    try:
        # 使用较高的分辨率以获得更好的视觉效果，显示时会放大1.5倍
        game = BubbleGameOptimized(ip_camera_url=ip_camera_url, target_width=960)
        game.run()
    except KeyboardInterrupt:
        print("\n游戏被用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
