import cv2
from demo_config import get_required_env


def draw_line(img, color, wt, lx, ly, rx, ry):
    img = cv2.line(img, (lx, ly), (rx, ry), color, wt)

    return img


def draw_area(img, color, wt, lx, ly, rx, ry, alpha):
    # draw several lines
    img = cv2.line(img, (lx, ly), (rx, ry), color, wt)
    img = cv2.line(img, (lx, alpha), (lx, ly), color, wt)
    img = cv2.line(img, (rx, alpha), (rx, ry), color, wt)
    img = cv2.line(img, (lx, alpha), (rx, alpha), color, wt)

    return img


# 打开RTSP视频流
# h265，不需要指定端口号，后面的/h265/ch1/main/av_stream应为海康摄像头统一格式

if __name__ == '__main__':
    # 20250918，改为子码流，降低分辨率，使用主码流非常卡，会找不到POC
    cap = cv2.VideoCapture(get_required_env("FENCE_RTSP_URL"))

    # 获取视频流的分辨率
    # width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    # height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # print(f"视频流的分辨率: {width}x{height}")
    # cap.release()
    # 输出：视频流的分辨率: 2560x1440

    ret,frame = cap.read()
    while ret:
        ret,frame = cap.read()
        cv2.namedWindow("frame", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("frame", 800, 600)

        # BGR, red: (0, 0, 255)
        # lx, ly, rx, ry, alpha
        # lx, ly, rx, ry, alpha = 20, 900, 1310, 1040, 510
        # frame = draw_area(frame, (0, 0, 255), 10, lx, ly, rx, ry, alpha)
        # frame = draw_area(frame, (0, 0, 255), 10, 1970, 1010, 2300, 990, 510)
        frame = draw_line(frame, (0, 0, 255), 10, 680, 300, 1800, 490)

        # 左侧报警区域
        frame = draw_line(frame, (0, 0, 255), 10, 1240, 1100, 1100, 970) # 右纵
        frame = draw_line(frame, (0, 0, 255), 10, 1240, 1100, 890, 1100) # 下横
        frame = draw_line(frame, (0, 0, 255), 10, 840, 950, 890, 1100) # 左纵
        frame = draw_line(frame, (0, 0, 255), 10, 840, 950, 1100, 970) # 上横

        # 右侧报警区域
        frame = draw_line(frame, (0, 255, 255), 10, 2190, 1030, 2210, 860) # 右纵
        frame = draw_line(frame, (0, 255, 255), 10, 2190, 1030, 1980, 1060) # 下横
        frame = draw_line(frame, (0, 255, 255), 10, 2010, 890, 1980, 1060) # 左纵
        frame = draw_line(frame, (0, 255, 255), 10, 2010, 890, 2210, 860) # 上横

        cv2.imshow("frame",frame)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    cap.release()
