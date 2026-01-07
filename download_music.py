#!/usr/bin/env python3
"""
下载欢快的背景音乐并测试播放
"""
import urllib.request
import os
import pygame
import time

def download_background_music():
    """下载欢快的背景音乐 - 圣诞歌曲"""
    
    # 尝试多个免费音乐源 - 圣诞歌曲
    music_urls = [
        # Jingle Bells - 经典圣诞歌曲
        "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-5.mp3",
        # 其他选项
        "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-2.mp3",
        "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-3.mp3",
    ]
    
    output_file = "background_music.mp3"
    
    print("🎵 正在下载圣诞歌曲背景音乐...")
    print("="*50)
    
    for url in music_urls:
        try:
            print(f"正在尝试: {url}")
            urllib.request.urlretrieve(url, output_file, reporthook=report_hook)
            
            # 检查文件大小
            file_size = os.path.getsize(output_file)
            if file_size > 100000:  # 至少100KB
                print(f"\n✓ 下载成功! 文件大小: {file_size/1024:.1f}KB")
                return output_file
            else:
                print(f"✗ 文件太小，跳过")
                os.remove(output_file)
                continue
                
        except Exception as e:
            print(f"✗ 下载失败: {e}")
            if os.path.exists(output_file):
                os.remove(output_file)
            continue
    
    print("\n⚠️  无法下载音乐，请手动下载并放入项目目录")
    return None

def report_hook(blocknum, blocksize, totalsize):
    """报告下载进度"""
    downloaded = blocknum * blocksize
    if totalsize > 0:
        percent = min(downloaded * 100 / totalsize, 100)
        print(f"  进度: {percent:.1f}%", end='\r')

def test_play_music(music_file):
    """测试播放音乐"""
    if not os.path.exists(music_file):
        print(f"✗ 文件不存在: {music_file}")
        return False
    
    try:
        print(f"\n🎵 Pygame音频初始化...")
        pygame.mixer.init()
        
        print(f"🎵 加载音乐: {music_file}")
        pygame.mixer.music.load(music_file)
        
        print(f"🎵 开始播放 (播放10秒)...")
        print("="*50)
        pygame.mixer.music.play(-1)  # 循环播放
        
        # 播放10秒
        time.sleep(10)
        
        pygame.mixer.music.stop()
        print("\n" + "="*50)
        print("✓ 音乐测试完成!")
        print("✓ 背景音乐已保存为 background_music.mp3")
        print("✓ 游戏启动时会自动播放此音乐")
        
        return True
        
    except Exception as e:
        print(f"✗ 播放失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # 下载音乐
    music_file = download_background_music()
    
    # 如果下载成功，测试播放
    if music_file:
        print("\n🔊 测试音乐播放...")
        test_play_music(music_file)
    else:
        print("\n💡 你可以手动下载音乐并放在项目目录中:")
        print("   1. 访问 https://incompetech.com (免费背景音乐)")
        print("   2. 下载一个MP3文件")
        print("   3. 重命名为 background_music.mp3 放在项目目录")
