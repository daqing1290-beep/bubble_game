"""
气泡游戏 - 通过手势触摸来炸裂气泡
使用 webcam 捕获视频，渲染逼真的气泡，并通过颜色检测识别手势
"""
import cv2
import numpy as np
import random
import math
import urllib.request
from dataclasses import dataclass
from typing import List, Tuple, Optional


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
            return self.pop_frame < 15  # 爆炸动画持续15帧
        
        # 向上移动
        self.y -= self.speed
        
        # 左右摇摆效果
        self.wobble_offset += self.wobble_speed
        
        # 逐渐变淡（到达顶部时）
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


class BubbleGame:
    """气泡游戏主类"""
    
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
            # IP摄像头模式 - 不使用VideoCapture，直接读取MJPEG流或图片
            self.cap = None
            print(f"使用IP摄像头: {ip_camera_url}")
        else:
            # 普通摄像头模式
            self.cap = cv2.VideoCapture(camera_source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print(f"使用摄像头索引: {camera_source}")
        
        # 游戏状态
        self.bubbles: List[Bubble] = []
        self.score = 0
        self.frame_count = 0
        self.spawn_interval = 30  # 每30帧生成一个气泡
        
        # 多范围肤色检测参数 (HSV色彩空间)
        # 范围1: 偏红色肤色
        self.lower_skin1 = np.array([0, 30, 60], dtype=np.uint8)
        self.upper_skin1 = np.array([20, 150, 255], dtype=np.uint8)
        # 范围2: 偏黄色肤色
        self.lower_skin2 = np.array([20, 30, 60], dtype=np.uint8)
        self.upper_skin2 = np.array([35, 150, 255], dtype=np.uint8)
        
        # 背景减除器（用于运动检测）
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50, detectShadows=False)
        
        # 调试模式
        self.debug_mode = True  # 显示检测过程
        
        # 上一帧的手指位置（用于平滑）
        self.prev_fingers = []
        
        # 获取视频尺寸
        ret, frame = self.read_frame()
        if ret:
            self.height, self.width = frame.shape[:2]
        else:
            self.height, self.width = 720, 1280
    
    def read_frame(self):
        """读取一帧图像（支持IP摄像头和普通摄像头）"""
        if self.use_ip_camera:
            try:
                # 从IP摄像头读取图像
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
            # 爆炸效果
            self.draw_pop_effect(frame, wobble_x, y, radius, bubble.pop_frame)
            return
        
        # 创建一个透明图层
        overlay = frame.copy()
        
        # 主气泡体（半透明）
        color = bubble.color
        alpha = bubble.alpha * 0.3
        
        # 绘制主圆圈
        cv2.circle(overlay, (wobble_x, y), radius, color, -1)
        
        # 绘制高光效果（左上角）
        highlight_offset_x = int(-radius * 0.3)
        highlight_offset_y = int(-radius * 0.3)
        highlight_radius = int(radius * 0.3)
        cv2.circle(overlay, 
                  (wobble_x + highlight_offset_x, y + highlight_offset_y),
                  highlight_radius,
                  (255, 255, 255),
                  -1)
        
        # 绘制次级高光
        highlight2_offset_x = int(-radius * 0.15)
        highlight2_offset_y = int(-radius * 0.4)
        highlight2_radius = int(radius * 0.15)
        cv2.circle(overlay,
                  (wobble_x + highlight2_offset_x, y + highlight2_offset_y),
                  highlight2_radius,
                  (255, 255, 255),
                  -1)
        
        # 混合图层
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 绘制气泡边缘（更明显）
        edge_color = tuple([int(c * 0.7) for c in color])
        cv2.circle(frame, (wobble_x, y), radius, edge_color, 2)
        
        # 顶部边缘高光
        cv2.ellipse(frame,
                   (wobble_x, y - int(radius * 0.6)),
                   (int(radius * 0.8), int(radius * 0.2)),
                   0, 0, 180,
                   (255, 255, 255),
                   1)
    
    def draw_pop_effect(self, frame, x: int, y: int, radius: int, pop_frame: int):
        """绘制气泡爆炸效果"""
        # 扩散的圆圈
        progress = pop_frame / 15.0
        expand_radius = int(radius * (1 + progress * 2))
        alpha = 1.0 - progress
        
        # 绘制扩散圆圈
        overlay = frame.copy()
        color = (200, 200, 255)
        cv2.circle(overlay, (x, y), expand_radius, color, 2)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 绘制飞溅的小圆点
        num_particles = 8
        for i in range(num_particles):
            angle = (i / num_particles) * 2 * math.pi
            distance = radius * progress * 2
            px = int(x + math.cos(angle) * distance)
            py = int(y + math.sin(angle) * distance)
            particle_radius = max(1, int(5 * (1 - progress)))
            cv2.circle(frame, (px, py), particle_radius, color, -1)
    
    def get_finger_positions(self, frame) -> List[Tuple[int, int]]:
        """使用运动检测+肤色检测获取手指位置"""
        # 1. 背景减除（检测运动区域）
        fg_mask = self.bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        
        # 2. 转换到HSV色彩空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 3. 创建多范围肤色掩码
        mask1 = cv2.inRange(hsv, self.lower_skin1, self.upper_skin1)
        mask2 = cv2.inRange(hsv, self.lower_skin2, self.upper_skin2)
        skin_mask = cv2.bitwise_or(mask1, mask2)
        
        # 4. 结合运动掩码和肤色掩码
        combined_mask = cv2.bitwise_and(skin_mask, fg_mask)
        
        # 5. 形态学操作去除噪声
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 调试显示
        if self.debug_mode:
            debug_window = np.hstack([skin_mask, fg_mask, combined_mask])
            cv2.imshow('Debug: Skin | Motion | Combined', debug_window)
        
        # 6. 查找轮廓
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        finger_positions = []
        
        # 7. 找到最大的轮廓（假设是手）
        if contours:
            # 按面积排序，取最大的2个
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # 忽略太小的轮廓
                if area < 2000:
                    continue
                
                # 忽略太大的轮廓（可能是整个身体）
                if area > self.width * self.height * 0.3:
                    continue
                
                # 计算凸包和凸包缺陷
                hull = cv2.convexHull(contour, returnPoints=False)
                
                if len(hull) > 3:
                    try:
                        defects = cv2.convexityDefects(contour, hull)
                        
                        # 找到手指尖（凸起点）
                        if defects is not None:
                            finger_tips = []
                            for i in range(defects.shape[0]):
                                s, e, f, d = defects[i, 0]
                                start = tuple(contour[s][0])
                                end = tuple(contour[e][0])
                                far = tuple(contour[f][0])
                                
                                # 计算角度
                                a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                                b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                                c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                                
                                if b > 0 and c > 0:
                                    angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c))
                                    
                                    # 如果角度小于90度，认为是手指
                                    if angle <= np.pi/2 and d > 10000:
                                        finger_tips.append(start)
                                        if self.debug_mode:
                                            cv2.circle(frame, start, 8, (255, 0, 0), -1)
                            
                            # 如果找到手指，使用最高的点
                            if finger_tips:
                                highest = min(finger_tips, key=lambda p: p[1])
                                finger_positions.append(highest)
                    except:
                        pass
                
                # 如果凸包方法失败，使用简单的最高点
                if not finger_positions:
                    hull_points = cv2.convexHull(contour, returnPoints=True)
                    if len(hull_points) > 0:
                        topmost = tuple(hull_points[hull_points[:, :, 1].argmin()][0])
                        # 确保顶点在轮廓上部（不是底部）
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            if topmost[1] < cy:  # 在质心上方
                                finger_positions.append(topmost)
                
                # 绘制轮廓和手指位置
                if self.debug_mode:
                    cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
                    # 绘制质心
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cv2.circle(frame, (cx, cy), 5, (255, 255, 0), -1)
        
        # 8. 绘制最终的手指位置（更大更明显）
        for fx, fy in finger_positions:
            cv2.circle(frame, (fx, fy), 15, (0, 255, 0), -1)
            cv2.circle(frame, (fx, fy), 20, (0, 255, 0), 2)
        
        # 9. 位置平滑（减少抖动）
        if self.prev_fingers and finger_positions:
            smoothed = []
            for curr in finger_positions:
                # 找到最近的上一帧位置
                if self.prev_fingers:
                    distances = [np.sqrt((curr[0]-p[0])**2 + (curr[1]-p[1])**2) for p in self.prev_fingers]
                    min_idx = np.argmin(distances)
                    if distances[min_idx] < 100:  # 如果距离合理，进行平滑
                        prev = self.prev_fingers[min_idx]
                        smooth_x = int(curr[0] * 0.7 + prev[0] * 0.3)
                        smooth_y = int(curr[1] * 0.7 + prev[1] * 0.3)
                        smoothed.append((smooth_x, smooth_y))
                    else:
                        smoothed.append(curr)
                else:
                    smoothed.append(curr)
            finger_positions = smoothed
        
        self.prev_fingers = finger_positions.copy()
        
        return finger_positions
    
    def run(self):
        """运行游戏主循环"""
        print("气泡游戏已启动！")
        print("将手伸到摄像头前触碰气泡来炸裂它们")
        print("按 'q' 退出游戏")
        
        while True:
            ret, frame = self.read_frame()
            if not ret:
                print("无法读取摄像头")
                break
            
            # 水平翻转图像（镜像效果）
            frame = cv2.flip(frame, 1)
            
            # 生成新气泡
            self.frame_count += 1
            if self.frame_count % self.spawn_interval == 0:
                self.spawn_bubble()
            
            # 获取手指位置（基于肤色检测）
            finger_positions = self.get_finger_positions(frame)
            
            # 更新和绘制气泡
            bubbles_to_remove = []
            for i, bubble in enumerate(self.bubbles):
                # 检测碰撞
                for fx, fy in finger_positions:
                    if bubble.is_touched(fx, fy) and not bubble.popping:
                        bubble.pop()
                        self.score += 1
                        break
                
                # 更新气泡
                if not bubble.update():
                    bubbles_to_remove.append(i)
                else:
                    self.draw_bubble(frame, bubble)
            
            # 移除消失的气泡
            for i in reversed(bubbles_to_remove):
                del self.bubbles[i]
            
            # 绘制得分和调试信息
            cv2.putText(frame, f'Score: {self.score}', (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f'Bubbles: {len(self.bubbles)}', (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f'Fingers: {len(finger_positions)}', (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'q' to quit, 'd' to toggle debug", (10, self.height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # 显示帧
            cv2.imshow('Bubble Game', frame)
            
            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode
                print(f"调试模式: {'开启' if self.debug_mode else '关闭'}")
        
        # 清理资源
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n游戏结束！最终得分: {self.score}")


def main():
    """主函数"""
    import sys
    
    # IP摄像头配置
    ip_camera_base = "http://192.168.0.100:8080"
    
    # 常见的IP摄像头端点
    possible_endpoints = [
        f"{ip_camera_base}/shot.jpg",      # IP Webcam (Android)
        f"{ip_camera_base}/photo.jpg",     # 备选端点
        f"{ip_camera_base}/video",         # MJPEG流
    ]
    
    print("尝试连接IP摄像头...")
    ip_camera_url = None
    
    # 尝试不同的端点
    for endpoint in possible_endpoints:
        try:
            print(f"尝试: {endpoint}")
            response = urllib.request.urlopen(endpoint, timeout=3)
            if response.getcode() == 200:
                ip_camera_url = endpoint
                print(f"✓ 成功连接: {endpoint}")
                break
        except Exception as e:
            print(f"✗ 失败: {e}")
            continue
    
    if ip_camera_url is None:
        print("\n无法连接到IP摄像头，请检查：")
        print("1. IP地址和端口是否正确 (192.168.0.100:8080)")
        print("2. 手机/摄像头是否在同一网络")
        print("3. IP Webcam应用是否正在运行")
        sys.exit(1)
    
    try:
        game = BubbleGame(ip_camera_url=ip_camera_url)
        game.run()
    except KeyboardInterrupt:
        print("\n游戏被用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
