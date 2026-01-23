#!/usr/bin/env python3
"""
ZMQ双目相机模拟器

模拟通过ZMQ发送双目图像数据，用于测试ZMQ相机功能。
支持使用本地USB相机或生成测试图案。
"""

import argparse
import cv2
import zmq
import numpy as np
import time


def create_checkerboard_pattern(width: int, height: int, square_size: int = 50) -> np.ndarray:
    """创建棋盘格测试图案"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    for y in range(0, height, square_size):
        for x in range(0, width, square_size):
            if ((x // square_size) + (y // square_size)) % 2 == 0:
                img[y:y+square_size, x:x+square_size] = 255
    
    return img


def create_gradient_pattern(width: int, height: int) -> np.ndarray:
    """创建渐变测试图案"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    for x in range(width):
        value = int(255 * x / width)
        img[:, x] = [value, 128, 255 - value]
    
    return img


def add_timestamp(img: np.ndarray, timestamp: float, label: str = "") -> np.ndarray:
    """在图像上添加时间戳"""
    img = img.copy()
    text = f"{label} {time.strftime('%H:%M:%S', time.localtime(timestamp))}.{int((timestamp % 1) * 1000):03d}"
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return img


def run_pattern_mode(socket: zmq.Socket, width: int, height: int, fps: int, pattern: str):
    """使用测试图案模式"""
    print(f"[Simulator] 使用测试图案模式: {pattern}")
    print(f"[Simulator] 分辨率: {width}x{height}, FPS: {fps}")
    
    frame_interval = 1.0 / fps
    frame_count = 0
    
    while True:
        start_time = time.time()
        
        # 生成左右图像
        if pattern == "checkerboard":
            left = create_checkerboard_pattern(width, height)
            right = create_checkerboard_pattern(width, height, 40)  # 不同大小的棋盘格
        elif pattern == "gradient":
            left = create_gradient_pattern(width, height)
            right = np.flip(left, axis=1).copy()  # 水平翻转
        else:  # moving
            # 移动的圆形
            left = np.zeros((height, width, 3), dtype=np.uint8)
            right = np.zeros((height, width, 3), dtype=np.uint8)
            
            x_offset = int((np.sin(frame_count * 0.05) + 1) * (width - 100) / 2 + 50)
            y_offset = int((np.cos(frame_count * 0.03) + 1) * (height - 100) / 2 + 50)
            
            cv2.circle(left, (x_offset, y_offset), 40, (0, 255, 0), -1)
            cv2.circle(right, (x_offset + 20, y_offset), 40, (0, 0, 255), -1)
        
        # 添加时间戳
        timestamp = time.time()
        left = add_timestamp(left, timestamp, "L")
        right = add_timestamp(right, timestamp, "R")
        
        # 拼接左右图像
        combined = np.hstack([left, right])
        
        # 编码为JPEG
        _, jpg_data = cv2.imencode('.jpg', combined, [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        # 发送
        socket.send(jpg_data.tobytes())
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"[Simulator] 已发送 {frame_count} 帧")
        
        # 控制帧率
        elapsed = time.time() - start_time
        if elapsed < frame_interval:
            time.sleep(frame_interval - elapsed)


def run_camera_mode(socket: zmq.Socket, camera_index: int, width: int, height: int, fps: int):
    """使用本地相机模式"""
    print(f"[Simulator] 使用本地相机模式: 设备 {camera_index}")
    
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[Simulator] 错误: 无法打开相机 {camera_index}")
        return
    
    # 尝试设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width * 2)  # 双目宽度
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    
    # 读取实际分辨率
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Simulator] 相机分辨率: {actual_width}x{actual_height}")
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Simulator] 读取帧失败")
                time.sleep(0.1)
                continue
            
            # 添加时间戳
            timestamp = time.time()
            h, w = frame.shape[:2]
            
            # 如果是拼接图像，在左右两侧添加标签
            if w > h * 1.5:
                mid = w // 2
                left = frame[:, :mid]
                right = frame[:, mid:]
                left = add_timestamp(left, timestamp, "L")
                right = add_timestamp(right, timestamp, "R")
                frame = np.hstack([left, right])
            else:
                frame = add_timestamp(frame, timestamp, "")
            
            # 编码为JPEG
            _, jpg_data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            
            # 发送
            socket.send(jpg_data.tobytes())
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"[Simulator] 已发送 {frame_count} 帧")
                
    except KeyboardInterrupt:
        print("\n[Simulator] 用户中断")
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description="ZMQ双目相机模拟器")
    parser.add_argument("--port", "-p", type=int, default=5555, help="ZMQ端口号 (默认: 5555)")
    parser.add_argument("--address", "-a", type=str, default="*", help="绑定地址 (默认: * 绑定所有接口)")
    parser.add_argument("--width", "-W", type=int, default=640, help="单目图像宽度 (默认: 640)")
    parser.add_argument("--height", "-H", type=int, default=480, help="图像高度 (默认: 480)")
    parser.add_argument("--fps", "-f", type=int, default=30, help="帧率 (默认: 30)")
    parser.add_argument("--camera", "-c", type=int, default=None, help="使用本地相机 (设备索引)")
    parser.add_argument("--pattern", type=str, default="moving", 
                        choices=["checkerboard", "gradient", "moving"],
                        help="测试图案类型 (默认: moving)")
    
    args = parser.parse_args()
    
    # 创建ZMQ上下文和socket
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    
    bind_address = f"tcp://{args.address}:{args.port}"
    socket.bind(bind_address)
    print(f"[Simulator] ZMQ服务器已启动: {bind_address}")
    print(f"[Simulator] 客户端连接地址: tcp://127.0.0.1:{args.port} 或 tcp://<本机IP>:{args.port}")
    
    # 等待订阅者连接
    print("[Simulator] 等待客户端连接...")
    time.sleep(1)
    
    try:
        if args.camera is not None:
            run_camera_mode(socket, args.camera, args.width, args.height, args.fps)
        else:
            run_pattern_mode(socket, args.width, args.height, args.fps, args.pattern)
    except KeyboardInterrupt:
        print("\n[Simulator] 正在关闭...")
    finally:
        socket.close()
        context.term()
        print("[Simulator] 服务器已关闭")


if __name__ == "__main__":
    main()
