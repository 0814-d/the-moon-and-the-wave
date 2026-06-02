import numpy as np
import cv2
import os

def generate_ocean_wave_frame(width, height, time_val, base_freq, num_waves=5):
    """
    生成单帧海浪图像
    使用多层正弦波叠加模拟真实海浪
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    x = np.arange(width)
    y = np.arange(height)
    X, Y = np.meshgrid(x, y)
    
    wave_height = np.zeros((height, width))
    
    for i in range(num_waves):
        freq_multiplier = 1 + i * 0.5
        amp_multiplier = 1 / (i + 1)
        phase_offset = i * np.pi / 4
        
        wave = amp_multiplier * np.sin(
            2 * np.pi * base_freq * freq_multiplier * X / width + 
            time_val * (1 + i * 0.3) + 
            phase_offset
        )
        wave += amp_multiplier * 0.5 * np.sin(
            2 * np.pi * base_freq * freq_multiplier * 0.7 * Y / height + 
            time_val * 0.8 * (1 + i * 0.2) + 
            phase_offset * 1.5
        )
        wave_height += wave
    
    wave_height = (wave_height - wave_height.min()) / (wave_height.max() - wave_height.min())
    
    deep_blue = np.array([139, 69, 19])
    mid_blue = np.array([65, 105, 225])
    light_blue = np.array([135, 206, 250])
    foam_white = np.array([245, 245, 245])
    
    for y_idx in range(height):
        for x_idx in range(width):
            wh = wave_height[y_idx, x_idx]
            y_factor = y_idx / height
            
            if wh > 0.85:
                color = foam_white
            elif wh > 0.7:
                t = (wh - 0.7) / 0.15
                color = light_blue * (1 - t) + foam_white * t
            elif wh > 0.5:
                t = (wh - 0.5) / 0.2
                color = mid_blue * (1 - t) + light_blue * t
            elif wh > 0.3:
                t = (wh - 0.3) / 0.2
                color = deep_blue * (1 - t) + mid_blue * t
            else:
                color = deep_blue
            
            depth_factor = 1 - y_factor * 0.3
            color = color * depth_factor
            img[y_idx, x_idx] = np.clip(color, 0, 255).astype(np.uint8)
    
    return img

def generate_ocean_wave_frame_v2(width, height, time_val, base_freq):
    """
    更逼真的海浪生成方法
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    x = np.linspace(0, 4 * np.pi, width)
    y = np.linspace(0, 2 * np.pi, height)
    X, Y = np.meshgrid(x, y)
    
    wave = np.zeros((height, width))
    
    wave += 0.5 * np.sin(X * base_freq + time_val * base_freq * 2)
    wave += 0.3 * np.sin(X * base_freq * 1.5 + Y * 0.5 + time_val * base_freq * 1.5)
    wave += 0.2 * np.sin(X * base_freq * 2.3 + time_val * base_freq * 3)
    wave += 0.15 * np.sin(X * base_freq * 0.7 + Y * 0.8 + time_val * base_freq * 1.2)
    wave += 0.1 * np.cos(X * base_freq * 3.1 + time_val * base_freq * 4)
    
    wave = (wave - wave.min()) / (wave.max() - wave.min())
    
    deep_ocean = np.array([25, 25, 112])
    ocean_blue = np.array([0, 105, 148])
    surface_blue = np.array([70, 130, 180])
    light_surface = np.array([176, 224, 230])
    foam = np.array([255, 255, 255])
    
    for y_idx in range(height):
        for x_idx in range(width):
            w = wave[y_idx, x_idx]
            
            if w > 0.88:
                color = foam
            elif w > 0.78:
                t = (w - 0.78) / 0.1
                color = light_surface * (1 - t) + foam * t
            elif w > 0.6:
                t = (w - 0.6) / 0.18
                color = surface_blue * (1 - t) + light_surface * t
            elif w > 0.4:
                t = (w - 0.4) / 0.2
                color = ocean_blue * (1 - t) + surface_blue * t
            else:
                t = w / 0.4
                color = deep_ocean * (1 - t) + ocean_blue * t
            
            img[y_idx, x_idx] = np.clip(color, 0, 255).astype(np.uint8)
    
    return img

def add_foam_effect(img, wave_height, threshold=0.85):
    """
    添加泡沫效果
    """
    foam_mask = wave_height > threshold
    noise = np.random.randint(0, 30, img.shape[:2])
    img[foam_mask] = np.clip(img[foam_mask] + noise[foam_mask, np.newaxis], 0, 255)
    return img

def generate_wave_video(output_path, width=1920, height=1080, fps=30, duration=20):
    """
    生成海浪波动频率由低到高的视频
    
    参数:
        output_path: 输出视频路径
        width: 视频宽度
        height: 视频高度
        fps: 帧率
        duration: 视频时长(秒)
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = fps * duration
    
    freq_start = 0.3
    freq_end = 2.5
    
    print(f"开始生成海浪视频...")
    print(f"分辨率: {width}x{height}")
    print(f"帧率: {fps} fps")
    print(f"时长: {duration} 秒")
    print(f"总帧数: {total_frames}")
    print(f"频率范围: {freq_start} -> {freq_end}")
    
    for frame_num in range(int(total_frames)):
        progress = frame_num / total_frames
        
        current_freq = freq_start + (freq_end - freq_start) * progress
        
        time_val = frame_num / fps
        
        frame = generate_ocean_wave_frame_v2(width, height, time_val, current_freq)
        
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        out.write(frame_bgr)
        
        if frame_num % 30 == 0:
            print(f"进度: {progress*100:.1f}% (帧 {frame_num}/{int(total_frames)})")
    
    out.release()
    print(f"\n视频已保存到: {output_path}")

def main():
    output_dir = r"e:\我的硕士\研一\李文华互动媒体设计\潮汐装置\海浪"
    output_path = os.path.join(output_dir, "海浪频率变化.mp4")
    
    generate_wave_video(
        output_path=output_path,
        width=1920,
        height=1080,
        fps=30,
        duration=20
    )

if __name__ == "__main__":
    main()