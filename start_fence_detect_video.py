#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：ultralytics-8.2.77
@File    ：start_fence_detect_video.py
'''
import sys

import cv2
import time
import os
from datetime import datetime
# from ftplib import FTP
# import urllib.request
import requests
from threading import Thread
from pathlib import Path

from demo_config import get_required_env
from ultralytics import YOLO


# def ftp_upload():
#     path = Path('.')
#     print("start thread")
#     ftp = FTP()
#     ftp.set_debuglevel(3)
#     ftp.encoding = "utf-8"
#     # 登录FTP服务器
#     print(ftp.getwelcome())
#     ftp.set_pasv(False)
#     ftp.cwd('/')
#     while True:
#         files = [file.name for file in path.rglob("*.png")]
#         for file in files:
#             print(file)
#             with open("./{}".format(file), 'rb') as f:
#                 upload_order = "STOR " + file
#                 ftp.storbinary(upload_order, f)
#         ftp.quit()
#         time.sleep(5)


def get_labels_from_txt(path):
    """从txt文件获取图片标签"""
    labels_dict = dict()
    with open(path) as f:
        for cat_id, label in enumerate(f.readlines()):
            labels_dict[cat_id] = label.strip()

    return labels_dict


def has_passed_line(point, polyline):
    status = 1
    poly_y = ((polyline[1][1] - polyline[0][1]) * (point[0] - polyline[0][0])) / (polyline[1][0] - polyline[0][0]) + polyline[0][1]
    if point[1] > poly_y:
        status = -1

    return status


def is_point_on_line(point, line_points):
    line_start = line_points[0]
    line_end = line_points[1]
    # 计算直线的斜率和截距
    slope = (line_end[1] - line_start[1]) / (line_end[0] - line_start[0])
    intercept = line_start[1] - slope * line_start[0]
    slope = int(slope)
    intercept = int(intercept)
    # slope = -(slope)
    # intercept = -(intercept)
    # print(slope)
    # print(intercept)

    # 判断点是否在直线上
    if abs(point[1] - (slope * point[0] + intercept)) < 1e-1:
        # print("on line")
        return True
    else:
        # print("off line")
        return False


def is_point_above_line(point, line_points):
    # 计算向量p1p2和p1p3
    point1 = line_points[0]
    point2 = line_points[1]
    v1 = (point2[0] - point1[0], point2[1] - point1[1])
    v2 = (point[0] - point1[0], point[1] - point1[1])

    # 计算叉乘的Z分量（二维情况下，我们只关心垂直于平面的分量）
    cross_product_z = v1[0] * v2[1] - v1[1] * v2[0]

    # 如果Z分量大于0，则点3在直线p1p2的上方
    return cross_product_z > 0


# 示例使用
# polygon = [(1, 1), (1, 4), (4, 4), (4, 1)]
# point = (2, 2)
# print(is_point_in_polygon(polygon, point))  # 输出: True

# point = (5, 5)
# print(is_point_in_polygon(polygon, point))  # 输出: False
def is_point_in_polygon(polygon, point):
    """
    判断一个点是否在多边形内部
    :param polygon: 多边形的顶点列表 [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    :param point: 要判断的点 (x, y)
    :return: True 如果点在多边形内部，否则 False
    """
    x, y = point
    n = len(polygon)
    inside = False

    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y

    return inside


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


# Extract bounding box coordinates
            # for result in results:
            #     for box in result.boxes:
            #         x1, y1, x2, y2 = box.xyxy[0]  # Get the coordinates of the bounding box
            #         # print(f"Bounding box coordinates: ({x1}, {y1}), ({x2}, {y2})")

# Visualize the results on the frame
            # annotated_frame = results[0].plot()
            # annotated_frame = draw_area(annotated_frame, (0, 0, 255), 3) # BGR, red: (0, 0, 255)

# Create output directory
            # output_folder = 'output/'
            # if not os.path.exists(output_folder):
            #     os.makedirs(output_folder)

# Open the RTSP video stream
# cap = cv2.VideoCapture(rtsp_url)

if __name__ == '__main__':
    # Load the YOLOv8 model
    model = YOLO("yolov8n_people_best.pt")

    # Open the video file
    video_path = get_required_env("FENCE_VIDEO_PATH")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")

    # Loop through the video frames
    while cap.isOpened():
        # Read a frame from the video
        success, frame = cap.read()

        if success:
            # Create output directory
            output_folder = 'output/'
            if not os.path.exists(output_folder):
                os.makedirs(output_folder)

            # BGR, red: (0, 0, 255)
            # lx, ly, rx, ry, alpha
            lx, ly, rx, ry, alpha = 130, 245, 363, 430, 140
            frame = draw_area(frame, (0, 0, 255), 3, lx, ly, rx, ry, alpha)

            # Run YOLOv8 inference on the frame
            results = model(frame)
            # print(results)

            # Set the confidence threshold
            confidence_threshold = 0.55

            # Filter results by confidence score
            filtered_results = []
            for result in results:
                filtered_boxes = [box for box in result.boxes if box.conf >= confidence_threshold]
                if filtered_boxes:
                    result.boxes = filtered_boxes
                    filtered_results.append(result)

            # Visualize the results on the frame
            if filtered_results:
                annotated_frame = filtered_results[0].plot()
                for result in filtered_results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0]  # Get the coordinates of the bounding box
                        print(x1)
                        print(y1)
                        print(x2)
                        print(y2)
                        point = ((int(x1)+int(x2))/2, int(y2))
                        print(point)
                        polygon = [(lx, ly), (rx, ry), (lx, ry), (ly, rx)]
                        if is_point_in_polygon(polygon, point) == True:
                            print("someone is crossing!")
                            # total_snapshot = 0
                            current_time = datetime.now()
                            current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                            file_name = output_folder + ("snapshot_{}.png").format(current_time_str)
                            cv2.imwrite(file_name, annotated_frame)
                            # output_folder = ''
                            upload_path = "snapshot_" + current_time_str + ".png"
                            # print("upload path: " + upload_path)
                            # total_snapshot += 1
            else:
                annotated_frame = frame

            # Display the annotated frame
            cv2.imshow("YOLOv8 Inference", annotated_frame)
            # Display the original frame (no bounding box)
            # cv2.imshow("YOLOv8 Inference", frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
        else:
            # Break the loop if the end of the video is reached
            break

    # Release the video capture object and close the display window
    cap.release()
    cv2.destroyAllWindows()
