#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：Fence Jumping Detection
@File    ：start_fence_detect_stream_debugv2.py
"""


import sys
from demo_config import get_required_env

import cv2
from ultralytics import YOLO
import os
from datetime import datetime
import requests
# from threading import Thread

# import time
# from ftplib import FTP
# import urllib.request
# from pathlib import Path


def get_labels_from_txt(path):
    """
    从txt文件获取图片标签
    """
    labels_dict = dict()
    with open(path) as f:
        for cat_id, label in enumerate(f.readlines()):
            labels_dict[cat_id] = label.strip()
    return labels_dict


def has_passed_line(point, polyline):
    """
    判断某个点是否跨越某一条直线
    """
    status = 1
    poly_y = ((polyline[1][1] - polyline[0][1]) * (point[0] - polyline[0][0])) / (polyline[1][0] - polyline[0][0]) + polyline[0][1]
    if point[1] > poly_y:
        status = -1
    return status


def is_point_on_line(point, line_points):
    """
    判断某个点是否刚好位于某一条直线上
    """
    line_start = line_points[0]
    line_end = line_points[1]
    # 计算直线的斜率和截距
    slope = (line_end[1] - line_start[1]) / (line_end[0] - line_start[0])
    intercept = line_start[1] - slope * line_start[0]
    slope = int(slope)
    intercept = int(intercept)

    # 判断点是否在直线上
    if abs(point[1] - (slope * point[0] + intercept)) < 1e-1:
        return True
    else:
        return False


def is_point_above_line(point, line_points):
    """
    判断某个点是否位于某一条直线的上方一侧
    """
    # 计算向量p1p2和p1p3
    point1 = line_points[0]
    point2 = line_points[1]
    v1 = (point2[0] - point1[0], point2[1] - point1[1])
    v2 = (point[0] - point1[0], point[1] - point1[1])

    # 计算叉乘的Z分量（二维情况下，我们只关心垂直于平面的分量）
    cross_product_z = v1[0] * v2[1] - v1[1] * v2[0]

    # 如果Z分量大于0，则点3在直线p1p2的上方
    return cross_product_z > 0


def is_point_in_polygon(point, polygon):
    """
    判断一个点是否在多边形内部
    :param polygon: 多边形的顶点列表 [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    :param point: 要判断的点 (x, y)
    :return: True 如果点在多边形内部，否则 False

    示例使用：
        polygon = [(1, 1), (1, 4), (4, 4), (4, 1)]
        point = (2, 2)
        print(is_point_in_polygon(point, polygon))  # 输出: True

        point = (5, 5)
        print(is_point_in_polygon(point, polygon))  # 输出: False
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
    """
    在图像上绘制一条横线
    """
    img = cv2.line(img, (lx, ly), (rx, ry), color, wt)

    return img


def draw_area(img, color, wt, lx, ly, rx, ry, alpha):
    """
    在图像上绘制几条线，形成一个四边形
    """
    img = cv2.line(img, (lx, ly), (rx, ry), color, wt)
    img = cv2.line(img, (lx, alpha), (lx, ly), color, wt)
    img = cv2.line(img, (rx, alpha), (rx, ry), color, wt)
    img = cv2.line(img, (lx, alpha), (rx, alpha), color, wt)

    return img


# 打开RTSP视频流
# h265，不需要指定端口号，后面的/h265/ch1/main/av_stream应为海康摄像头统一格式

if __name__ == '__main__':
    # 加载模型
    model = YOLO("yolov8n_people_best.pt")

    # 创建输出文件夹
    output_folder = 'output/'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 打开RTSP视频流
    rtsp_url = get_required_env("FENCE_RTSP_URL")
    upload_url = get_required_env("FENCE_UPLOAD_URL")
    frame_count = 1
    cap = cv2.VideoCapture(rtsp_url)

    # 循环视频流的每一帧
    while cap.isOpened():
        success, frame = cap.read()

        if frame_count != 6:
            frame_count += 1
            continue
        else:
            frame_count = 1

        if success:
            # cv2.namedWindow("Fence Jumping Detection_B5-B8", cv2.WINDOW_NORMAL)
            # cv2.resizeWindow("Fence Jumping Detection_B5-B8", 800, 600)

            # BGR, red: (0, 0, 255), yellow: (0, 255, 255), green: (0, 255, 0)
            # B5-B8人行闸机视野中远处的围栏标线（中间：用m代表，形状：横线）
            m_lx, m_ly, m_rx, m_ry = 680, 285, 1800, 460
            frame = draw_line(frame, (0, 255, 0), 10, m_lx, m_ly, m_rx, m_ry)

            # B5-B8人行闸机视野中左侧栏杆报警区域（左侧：用l代表，形状：四点多边形）
            l_lx, l_ly, l_rx, l_ry = 840, 950, 1240, 1100
            frame = draw_line(frame, (0, 0, 255), 10, 1240, 1100, 1100, 970) # 右纵线
            frame = draw_line(frame, (0, 0, 255), 10, 1240, 1100, 890, 1100) # 下横线
            frame = draw_line(frame, (0, 0, 255), 10, 840, 950, 890, 1100) # 左纵线
            frame = draw_line(frame, (0, 0, 255), 10, 840, 950, 1100, 970) # 上横线

            # B5-B8人行闸机视野中右侧栏杆报警区域（右侧：用r代表，形状：四点多边形）
            r_lx, r_ly, r_rx, r_ry = 2010, 890, 2190, 1030
            frame = draw_line(frame, (0, 255, 255), 10, 2190, 1030, 2210, 860) # 右纵线
            frame = draw_line(frame, (0, 255, 255), 10, 2190, 1030, 1980, 1060) # 下横线
            frame = draw_line(frame, (0, 255, 255), 10, 2010, 890, 1980, 1060) # 左纵线
            frame = draw_line(frame, (0, 255, 255), 10, 2010, 890, 2210, 860) # 上横线

            # 对每一帧进行检测
            results = model(frame)

            # 设置置信度
            confidence_threshold = 0.55

            # 根据置信度分数筛选检测结果
            filtered_results = []
            for result in results:
                filtered_boxes = [box for box in result.boxes if box.conf >= confidence_threshold]
                if filtered_boxes:
                    result.boxes = filtered_boxes
                    filtered_results.append(result)

            if filtered_results:
                annotated_frame = filtered_results[0].plot()
                for result in filtered_results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0]  # 获取检测框的坐标（左上和右下）
                        point = ((int(x1)+int(x2))/2, int(y2))
                        m_line = [[m_lx, m_ly], [m_rx, m_ry]]
                        l_polygon = [(890, 1100), (840, 950), (1140, 1010), (1240, 1100)]
                        r_polygon = [(1980, 1060), (2010, 890), (2210, 860), (2190, 1030)]

                        if is_point_in_polygon(point, l_polygon) == True:
                            current_time = datetime.now()
                            current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                            file_name = output_folder + ("snapshot_{}.png").format(current_time_str)
                            cv2.imwrite(file_name, annotated_frame)
                            file_path = "./output/snapshot_" + current_time_str + ".png"
                            with open(file_path, "rb") as file:
                                headers = {
                                    "Authorization": get_required_env("FENCE_API_TOKEN")
                                }
                                files = {
                                    "file": (file_path, file, "application/octet-stream")
                                }
                                response = requests.post(upload_url, headers=headers, files=files)
                            # For Debug Only
                            # print(response.status_code)
                            # print(response.json())
                        elif is_point_in_polygon(point, r_polygon) == True:
                            current_time = datetime.now()
                            current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                            file_name = output_folder + ("snapshot_{}.png").format(current_time_str)
                            cv2.imwrite(file_name, annotated_frame)
                            file_path = "./output/snapshot_" + current_time_str + ".png"
                            with open(file_path, "rb") as file:
                                headers = {
                                    "Authorization": get_required_env("FENCE_API_TOKEN")
                                }
                                files = {
                                    "file": (file_path, file, "application/octet-stream")
                                }
                                response = requests.post(upload_url, headers=headers, files=files)
                        elif is_point_above_line(point, m_line) == False & (y2-y1 <= 150):
                            current_time = datetime.now()
                            current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                            file_name = output_folder + ("snapshot_{}.png").format(current_time_str)
                            cv2.imwrite(file_name, annotated_frame)
                            file_path = "./output/snapshot_" + current_time_str + ".png"
                            with open(file_path, "rb") as file:
                                headers = {
                                    "Authorization": get_required_env("FENCE_API_TOKEN")
                                }
                                files = {
                                    "file": (file_path, file, "application/octet-stream")
                                }
                                response = requests.post(upload_url, headers=headers, files=files)
            else:
                annotated_frame = frame

            # cv2.imshow函数中可显示标记过的帧（annotated_frame），也可以显示原始帧（frame）
            # cv2.imshow("Fence Jumping Detection_B5-B8", annotated_frame)

            # 按下“q”可关闭窗口，终止检测
            # if cv2.waitKey(10) & 0xFF == ord("q"):
            #     break
        # else:
        #     # 当视频流终止，即结束循环
        #     break

    # 释放video capture对象，关闭创建的窗口
    cv2.destroyAllWindows()
    cap.release()
