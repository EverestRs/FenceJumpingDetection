import cv2
from demo_config import get_required_env
import time
from datetime import datetime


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

def openvideo():
    path = get_required_env("FENCE_RTSP_URL")
    vid = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    ret = True
    # print(cv2.getBuildInformation())
    fps = vid.get(cv2.CAP_PROP_FPS)
    width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sizes = (width, height)
    norm_x = 640 / 2560.0
    norm_y = 360 / 1440.0

    cnt = 0
    interval = 6

    # videowriter = cv2.VideoWriter(outpath, cv2.VideoWriter_fourcc(*'XVID'), fps, sizes)

    cv2.namedWindow("frame", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("frame", 800, 600)

    while ret:
        ret = vid.grab()  # go to next pointer, no read to memery
        cnt += 1
        ############## vid.read() # go to next pointer and read to memery
        if cnt % interval == 0:
            ret, frame = vid.retrieve() # read to memory
            # confirm resolution
            # if not ret or frame is None:
            #     print("retrieve failed")
            # else:
            #     h, w = frame.shape[:2]
            #     print("frame shape:", w, "x", h)

            # BGR, red: (0, 0, 255)
            # lx, ly, rx, ry, alpha
            # lx, ly, rx, ry, alpha = 20, 900, 1310, 1040, 510
            # frame = draw_area(frame, (0, 0, 255), 10, lx, ly, rx, ry, alpha)
            # frame = draw_area(frame, (0, 0, 255), 10, 1970, 1010, 2300, 990, 510)
            # 上方横线报警区域a0
            x1 = int(680 * norm_x)
            y1 = int(300 * norm_y)
            x2 = int(1800 * norm_x)
            y2 = int(490 * norm_y)
            wt = 2
            color = (0, 0, 255)
            # frame = draw_line(frame, color, wt, x1, y1, x2, y2)

            # 左侧报警区域a1
            a1rx1, a1ry1 = int(1000 * norm_x), int(1000 * norm_y) # 右下角
            a1lx1, a1ly1 = int(670 * norm_x), int(850 * norm_y) # 左上角
            a1lx2, a1ly2 = int(700 * norm_x), int(1010 * norm_y) # 左下角
            a1rx2, a1ry2 = int(1000 * norm_x), int(820 * norm_y) # 右上角
            frame = draw_line(frame, color, wt, a1rx1, a1ry1, a1rx2, a1ry2) # 右纵
            frame = draw_line(frame, color, wt, a1rx1, a1ry1, a1lx2, a1ly2) # 下横
            frame = draw_line(frame, color, wt, a1lx1, a1ly1, a1lx2, a1ly2) # 左纵
            frame = draw_line(frame, color, wt, a1lx1, a1ly1, a1rx2, a1ry2) # 上横

            # 右侧报警区域a2(不太好，需优化)
            a2rx1, a2ry1 = int(1980 * norm_x), int(900 * norm_y) # 右下角
            a2lx1, a2ly1 = int(1800 * norm_x), int(910 * norm_y) # 左下角
            a2lx2, a2ly2 = int(1820 * norm_x), int(750 * norm_y) # 左上角
            a2rx2, a2ry2 = int(2000 * norm_x), int(690 * norm_y) # 右上角
            frame = draw_line(frame, color, wt, a2rx1, a2ry1, a2rx2, a2ry2) # 右纵
            frame = draw_line(frame, color, wt, a2rx1, a2ry1, a2lx1, a2ly1) # 下横
            frame = draw_line(frame, color, wt, a2lx2, a2ly2, a2lx1, a2ly1) # 左纵
            frame = draw_line(frame, color, wt, a2lx2, a2ly2, a2rx2, a2ry2) # 上横

            cv2.imshow("frame",frame)
            # imgPath = str(cnt) + ".jpg"
            # cv2.imwrite(imgPath, frame)
            # videowriter.write(frame)
            # wait
            # grab drop some frame

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break
    # videowriter.release()

if __name__=="__main__":
    openvideo()

# 旧代码备份
# import cv2
# import time
# from datetime import datetime

# def openvideo():
#     vid = cv2.VideoCapture(path)
#     ret = True
#     print(cv2.getBuildInformation())
#     fps = vid.get(cv2.CAP_PROP_FPS)
#     width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     sizes = (width, height)

#     cnt = 0
#     interval = 6

#     videowriter = cv2.VideoWriter(outpath, cv2.VideoWriter_fourcc(*'XVID'), fps, sizes)

#     while ret:
#         ret = vid.grab()  # go to next pointer, no read to memery
#         cnt += 1
#         ############## vid.read() # go to next pointer and read to memery
#         if cnt % interval == 0:
#             ret, frame = vid.retrieve() # read to memery
#             imgPath = str(cnt) + ".jpg"
#             cv2.imwrite(imgPath, frame)
#             videowriter.write(frame)
#             # wait
#             # grab drop some frame
#     videowriter.release()

# if __name__=="__main__":
#     openvideo()
