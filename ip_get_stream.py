import cv2
from demo_config import get_required_env

# 摄像头IP地址
camera_ip = get_required_env("FENCE_CAMERA_URL")

# 打开视频流
cap = cv2.VideoCapture(camera_ip)

if not cap.isOpened():
    print("无法打开视频流")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("无法接收帧 (流结束?)")
        break

    # 显示帧
    cv2.imshow('Video Stream', frame)

    # 按下 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()