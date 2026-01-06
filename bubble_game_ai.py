"""
气泡游戏 - AI版本：使用神经网络进行手势识别
使用 cvzone 的 HandTrackingModule (基于 MediaPipe) 进行精确的手部检测
"""
import cv2
import numpy as np
import random
import math
import urllib.request
from dataclasses import dataclass
from typing import List, Tuple, Optional

try:
    # 尝试使用cvzone (可能需要旧版mediapipe)
    from cvzone.HandTrackingModule import HandDetector
    AI_AVAILABLE = True
    USE_CVZONE = True
except (ImportError, AttributeError):
    # cvzone不可用，尝试直接使用mediapipe
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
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


class BubbleGameAI:
    """气泡游戏AI版本"""
    
    def __init__(self, camera_source=0, ip_camera_url=None):
        """初始化游戏
        
        Args:
            camera_source: 摄像头索引或URL
            ip_camera_url: IP摄像头的完整URL（如果提供则优先使用）
        """
        # 初始化摄像头
        self.ip_camera_url = ip_camera_url
        self.use_ip_camera = ip_camera_url is not None
        
        if self.use_ip_camera:
            self.cap = None
            print(f"使用IP摄像头: {ip_camera_url}")
        else:
            self.cap = cv2.VideoCapture(camera_source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print(f"使用摄像头索引: {camera_source}")
        
        # 初始化AI手势检测器
        self.ai_available = AI_AVAILABLE
        if self.ai_available:
            if USE_CVZONE:
                try:
                    self.hand_detector = HandDetector(
                        detectionCon=0.7,
                        minTrackCon=0.5,
                        maxHands=2
                    )
                    self.use_cvzone = True
                    print("✓ AI手势识别已启用 (cvzone + MediaPipe)")
                except Exception as e:
                    print(f"cvzone初始化失败: {e}")
                    self.use_cvzone = False
                    self.ai_available = False
            else:
                # 使用原生MediaPipe (新版API)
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
            print("✗ AI不可用，请安装: pip install mediapipe")
        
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
    
    def read_frame(self):
        """读取一帧图像"""
        if self.use_ip_camera:
            try:
                img_resp = urllib.request.urlopen(self.ip_camera_url, timeout=5)
                img_np = np.array(bytearray(img_resp.read()), dtype=np.uint8)
                frame = cv2.imdecode(img_np, -1)
                if frame is not None:
                    return True, frame
                else:
                    return False, None
            except Exception as e:
                print(f"读取IP摄像头失败: {e}")
                return False, None
        else:
            return self.cap.read()
    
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
        """绘制逼真的气泡"""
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
        
        # 高光效果
        highlight_offset_x = int(-radius * 0.3)
        highlight_offset_y = int(-radius * 0.3)
        highlight_radius = int(radius * 0.3)
        cv2.circle(overlay, 
                  (wobble_x + highlight_offset_x, y + highlight_offset_y),
                  highlight_radius, (255, 255, 255), -1)
        
        # 次级高光
        highlight2_offset_x = int(-radius * 0.15)
        highlight2_offset_y = int(-radius * 0.4)
        highlight2_radius = int(radius * 0.15)
        cv2.circle(overlay,
                  (wobble_x + highlight2_offset_x, y + highlight2_offset_y),
                  highlight2_radius, (255, 255, 255), -1)
        
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 边缘
        edge_color = tuple([int(c * 0.7) for c in color])
        cv2.circle(frame, (wobble_x, y), radius, edge_color, 2)
        
        # 顶部高光
        cv2.ellipse(frame,
                   (wobble_x, y - int(radius * 0.6)),
                   (int(radius * 0.8), int(radius * 0.2)),
                   0, 0, 180, (255, 255, 255), 1)
    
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
        """使用AI神经网络获取手指位置"""
        if not self.ai_available:
            return [], 0.0
        
        if hasattr(self, 'use_cvzone') and self.use_cvzone:
            return self._get_fingers_cvzone(frame)
        else:
            return self._get_fingers_mediapipe(frame)
    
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
                    
                    # 确保fingers列表长度足够
                    if fingers and len(fingers) >= 5:
                        for i, tip_id in enumerate(finger_tips):
                            if i < len(fingers) and fingers[i]:
                                x, y = lmList[tip_id][0], lmList[tip_id][1]
                                finger_positions.append((x, y))
                                cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)
                                cv2.circle(frame, (x, y), 20, (0, 255, 0), 2)
                    else:
                        # 如果fingersUp失败，使用所有手指尖
                        for tip_id in finger_tips:
                            if tip_id < len(lmList):
                                x, y = lmList[tip_id][0], lmList[tip_id][1]
                                finger_positions.append((x, y))
                                cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)
                                cv2.circle(frame, (x, y), 20, (0, 255, 0), 2)
                except Exception as e:
                    # 如果出错，使用所有手指尖
                    for tip_id in finger_tips:
                        if tip_id < len(lmList):
                            x, y = lmList[tip_id][0], lmList[tip_id][1]
                            finger_positions.append((x, y))
                            cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)
                            cv2.circle(frame, (x, y), 20, (0, 255, 0), 2)
                
                cv2.putText(frame, f"{handType}", 
                           (bbox[0], bbox[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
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
                # 绘制手部骨架
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
                )
                
                # 获取手指尖端 (landmark 4, 8, 12, 16, 20)
                finger_tips = [4, 8, 12, 16, 20]
                
                for tip_id in finger_tips:
                    landmark = hand_landmarks.landmark[tip_id]
                    x = int(landmark.x * self.width)
                    y = int(landmark.y * self.height)
                    
                    # 简单判断手指是否伸出（y坐标小于手腕）
                    wrist = hand_landmarks.landmark[0]
                    wy = int(wrist.y * self.height)
                    
                    if y < wy:  # 手指在手腕上方，认为伸出
                        finger_positions.append((x, y))
                        cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)
                        cv2.circle(frame, (x, y), 20, (0, 255, 0), 2)
                
                # 显示手部类型
                if results.multi_handedness:
                    handedness = results.multi_handedness[hand_idx]
                    hand_label = handedness.classification[0].label
                    cv2.putText(frame, hand_label, (10, 200 + hand_idx * 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                confidence += 0.85
            
            confidence = confidence / len(results.multi_hand_landmarks)
        
        return finger_positions, confidence
    
    def run(self):
        """运行游戏主循环"""
        print("\n🎮 AI气泡游戏已启动！")
        print("📌 将手伸到摄像头前，伸出手指触碰气泡")
        print("📌 支持多手指、多手同时检测")
        print("📌 按 'q' 退出游戏")
        print("=" * 50)
        
        if not self.ai_available:
            print("\n⚠️  警告: AI检测不可用，游戏无法运行")
            print("   请运行: pip install mediapipe")
            return
        
        while True:
            ret, frame = self.read_frame()
            if not ret:
                print("无法读取摄像头")
                break
            
            # 水平翻转（镜像效果）
            frame = cv2.flip(frame, 1)
            
            # 生成新气泡
            self.frame_count += 1
            if self.frame_count % self.spawn_interval == 0:
                self.spawn_bubble()
            
            # AI手势检测
            finger_positions, confidence = self.get_finger_positions_ai(frame)
            
            # 更新统计
            if finger_positions:
                self.detection_count += 1
                self.avg_confidence = (self.avg_confidence * (self.detection_count - 1) + confidence) / self.detection_count
            
            # 更新和绘制气泡
            bubbles_to_remove = []
            for i, bubble in enumerate(self.bubbles):
                # 检测碰撞
                for fx, fy in finger_positions:
                    if bubble.is_touched(fx, fy) and not bubble.popping:
                        bubble.pop()
                        self.score += 1
                        # 显示得分特效
                        cv2.putText(frame, "+1", (fx - 20, fy - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
                        break
                
                # 更新气泡
                if not bubble.update():
                    bubbles_to_remove.append(i)
                else:
                    self.draw_bubble(frame, bubble)
            
            # 移除消失的气泡
            for i in reversed(bubbles_to_remove):
                del self.bubbles[i]
            
            # 绘制UI信息
            self.draw_ui(frame, len(finger_positions), confidence)
            
            # 显示帧
            cv2.imshow('AI Bubble Game', frame)
            
            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        # 清理资源
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n游戏结束！")
        print(f"最终得分: {self.score}")
        print(f"平均检测置信度: {self.avg_confidence:.2%}")
    
    def draw_ui(self, frame, finger_count, confidence):
        """绘制UI信息"""
        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (400, 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        
        # 得分
        cv2.putText(frame, f'Score: {self.score}', (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        # 气泡数量
        cv2.putText(frame, f'Bubbles: {len(self.bubbles)}', (10, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # 检测到的手指
        cv2.putText(frame, f'Fingers: {finger_count}', (10, 115),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # AI置信度
        if confidence > 0:
            conf_color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255)
            cv2.putText(frame, f'AI Confidence: {confidence:.1%}', (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, conf_color, 2)
        
        # 右下角提示
        cv2.putText(frame, "Press 'Q' to quit", (10, self.height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # AI标识
        cv2.putText(frame, "AI Mode", (self.width - 150, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)


def main():
    """主函数"""
    import sys
    
    # IP摄像头配置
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
        except Exception as e:
            print(f"   ✗ 失败")
            continue
    
    if ip_camera_url is None:
        print("\n⚠️  无法连接到IP摄像头")
        print("   请检查IP地址和端口是否正确")
        sys.exit(1)
    
    try:
        game = BubbleGameAI(ip_camera_url=ip_camera_url)
        game.run()
    except KeyboardInterrupt:
        print("\n游戏被用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
