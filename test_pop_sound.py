#!/usr/bin/env python3
"""
测试泡泡破裂音效
"""
import pygame
import numpy as np
import math
import time

def test_pop_sound():
    """测试泡泡破裂音效"""
    try:
        # 初始化pygame音频
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        print("🎵 Pygame音频已初始化")
        print("🔊 播放泡泡破裂音效...\n")
        
        # 生成pop音效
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
            import random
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
        
        # 播放5次
        for i in range(5):
            print(f"   第 {i+1} 次播放...")
            sound.play()
            time.sleep(0.25)  # 等待音效播放完成
        
        print("\n✓ 音效测试完成！")
        print("如果能听到 5 声 \"POP\" 的爆炸音，说明音效系统正常。")
        
    except Exception as e:
        print(f"✗ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pop_sound()
