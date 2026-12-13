#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：Fence Jumping Detection (Pose with RoI, deprecated)
@File    ：start_fence_detect_stream_debugv3.py
"""


import sys
from demo_config import get_required_env

import torch
import numpy as np
import cv2
import copy
import math
import os

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops
from ultralytics.engine.results import Results
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime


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


def estimate_distance(bbox_width, bbox_height):
    """
    基于边界框的大小估算距离
    备注：
        1. 为了简化，假定距离和边界框的尺寸成反比
        2. 如果要更加准确的测量距离，需要结合摄像头标定
    """
    focal_length = 1000  # 焦距需要根据相机设定而修改
    known_width = 2.0  # 人体的大约宽度 (单位：米)
    distance = (known_width * focal_length) / bbox_width
    return distance


class YOLOv8Pose:
    def __init__(self, model_path, device='cpu', conf=0.25, iou=0.7):
        self.device = device
        self.conf = conf
        self.iou = iou
        self.model = self.load_model(model_path)
        self.letterbox = LetterBox([640, 640], auto=True, stride=32)

    def load_model(self, model_path):
        ckpt = torch.load(model_path, map_location=self.device)
        model = ckpt['model'].to(self.device).float()
        model.eval()
        return model

    def preprocess(self, img_path):
        im = cv2.imread(img_path)
        im = [im]
        orig_imgs = copy.deepcopy(im)
        im = [self.letterbox(image=x) for x in im]
        im = im[0][None]
        im = im[..., ::-1].transpose((0, 3, 1, 2))
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im)
        img = im.to(self.device)
        img = img.float()
        img /= 255
        return img, orig_imgs

    def infer(self, img):
        preds = self.model(img)
        prediction = ops.non_max_suppression(preds, self.conf, self.iou, agnostic=False, max_det=300, classes=None, nc=len(self.model.names))
        return prediction

    def postprocess(self, prediction, orig_imgs, img_shape, img_path):
        results = []
        for i, pred in enumerate(prediction):
            orig_img = orig_imgs[i] if isinstance(orig_imgs, list) else orig_imgs
            shape = orig_img.shape
            pred[:, :4] = ops.scale_boxes(img_shape, pred[:, :4], shape).round()
            pred_kpts = pred[:, 6:].view(len(pred), *self.model.kpt_shape) if len(pred) else pred[:, 6:]
            pred_kpts = ops.scale_coords(img_shape, pred_kpts, shape)

            results.append(
                Results(orig_img=orig_img,
                        path=img_path,
                        names=self.model.names,
                        boxes=pred[:, :6],
                        keypoints=pred_kpts))
        return results

    def plot_results(self, results, img):
        plot_args = {'line_width': None, 'boxes': True, 'conf': True, 'labels': True}
        plot_args['im_gpu'] = img[0]
        result = results[0]
        plotted_img = result.plot(**plot_args)
        return plotted_img

    def detect(self, img_path):
        img, orig_imgs = self.preprocess(img_path)
        prediction = self.infer(img)
        results = self.postprocess(prediction, orig_imgs, img.shape[2:], img_path)
        return results

    def show_results(self, results, img_path):
        img, _ = self.preprocess(img_path)
        plotted_img = self.plot_results(results, img)

        cv2.imshow('plotted_img', plotted_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def determine_pose(self, keypoints):
        """
        通过关键点判断人体的姿态
        :param keypoints: 关键点坐标和置信度，格式为 [(x1, y1, conf1), (x2, y2, conf2), ...]
        :return: 姿态类别： 'stand'（站立）, 'walk'（行走）, 'jump'（跳跃）, 'unknown'（未知）
        """
        # 如果关键点数量少于17个，直接返回'unknown'
        if len(keypoints) < 17:
            return 'unknown'

        # 定义一些关键点的索引
        left_ankle = keypoints[15]   # 左脚踝
        right_ankle = keypoints[16]  # 右脚踝
        left_knee = keypoints[13]    # 左膝盖
        right_knee = keypoints[14]   # 右膝盖
        left_hip = keypoints[11]     # 左髋关节
        right_hip = keypoints[12]    # 右髋关节

        # 获取关键点的坐标和置信度
        left_ankle_x, left_ankle_y, left_ankle_conf = left_ankle
        right_ankle_x, right_ankle_y, right_ankle_conf = right_ankle
        left_knee_x, left_knee_y, left_knee_conf = left_knee
        right_knee_x, right_knee_y, right_knee_conf = right_knee
        left_hip_x, left_hip_y, left_hip_conf = left_hip
        right_hip_x, right_hip_y, right_hip_conf = right_hip

        # 计算膝盖关节之间的角度
        def calculate_knee_angle(knee, hip, ankle):
            # 计算两个向量的夹角
            vector1 = (knee[0] - hip[0], knee[1] - hip[1])
            vector2 = (ankle[0] - knee[0], ankle[1] - knee[1])

            dot_product = vector1[0] * vector2[0] + vector1[1] * vector2[1]
            magnitude1 = math.sqrt(vector1[0]**2 + vector1[1]**2)
            magnitude2 = math.sqrt(vector2[0]**2 + vector2[1]**2)

            if magnitude1 * magnitude2 == 0:
                return 0

            cos_theta = dot_product / (magnitude1 * magnitude2)
            angle_rad = math.acos(cos_theta)
            angle_deg = math.degrees(angle_rad)
            return angle_deg

        # 简单的姿态判断逻辑
        if left_ankle_conf > 0.5 and right_ankle_conf > 0.5:
            # 在 OpenCV 坐标系中，y 坐标值越大，位置越低

            # 计算左脚角度
            knee_angle_left = calculate_knee_angle(left_knee, left_hip, left_ankle)
            # 计算右脚角度
            knee_angle_right = calculate_knee_angle(right_knee, right_hip, right_ankle)
            print("左脚角度,",knee_angle_left)
            print("右脚角度,",knee_angle_right)

            # 计算脚踝之间的距离
            ankle_distance = abs(left_ankle_x - right_ankle_x)
            # 计算膝盖之间的距离
            knee_distance = abs(left_knee_x - right_knee_x)
            print("脚踝之间的距离,",ankle_distance)
            print("膝盖之间的距离,",knee_distance)

            # 判断逻辑
            flag_0=left_ankle_y > left_knee_y > left_hip_y and right_ankle_y > right_knee_y > right_hip_y
            flag_1=knee_angle_left < 30 and knee_angle_right < 30
            flag_2=ankle_distance > knee_distance*1.5
            flag_3=ankle_distance < knee_distance*1.5

            # 如果左脚踝和右脚踝的 y 坐标都大于膝盖和髋关节的 y 坐标，并且膝盖之间的角度小于一定阈值，判定为站立
            if (flag_0 and flag_1 and flag_3):
                return '站立'

            # 如果脚踝之间的距离大于膝盖之间的距离，判定为行走
            if flag_2:
                return '行走'

            # 如果左脚踝和右脚踝的 y 坐标都大于髋关节的 y 坐标，并且膝盖之间的角度大于一定阈值，判定为跳跃
            if left_ankle_y > left_hip_y and right_ankle_y > right_hip_y:
                if knee_angle_left > 60 or knee_angle_right > 60:  # 设置角度阈值为160度
                    return '跳跃'

        # 如果以上条件都不满足，返回'unknown'
        return '未知'


    def get_results_as_dicts(self, results):
        results_list = []
        for result in results:
            for i, box in enumerate(result.boxes.data):
                cls_id = result.boxes.cls[i].item()       # 获取类别ID
                class_name = result.names.get(cls_id)
                confidence = result.boxes.conf[i].item()  # 获取置信度
                bbox = box[:4].tolist()                   # 获取边框坐标

                # 准备关键点信息
                keypoints = []
                if result.keypoints.has_visible:
                    for kpt in result.keypoints.data:
                        for point in kpt:
                            x, y, conf = point.tolist()
                            keypoints.append((x, y, conf))

                # 判断姿态
                pose = self.determine_pose(keypoints)

                result_dict = {
                    "class_name": class_name,
                    "boxes": bbox,
                    "confidence": confidence,
                    "keypoints": keypoints,
                    "pose": pose  # 增加姿态信息
                }
                results_list.append(result_dict)

        return results_list


# 打开RTSP视频流
# h265，不需要指定端口号，后面的/h265/ch1/main/av_stream应为海康摄像头统一格式

"""
只检测ROI区域
import cv2
import numpy as np
from ultralytics import YOLO

# 初始化YOLOv8模型
model = YOLO('yolov8n.pt')

# 打开摄像头
cap = cv2.VideoCapture(0)

# 定义感兴趣区域（ROI），例如四个矩形区域
rois = [
    (50, 50, 200, 200),  # (x, y, w, h)
    (300, 50, 200, 200),
    (50, 300, 200, 200),
    (300, 300, 200, 200)
]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 创建一个空白图像用于显示检测结果
    result_frame = np.zeros_like(frame)

    for (x, y, w, h) in rois:
        # 提取ROI
        roi = frame[y:y+h, x:x+w]

        # 对ROI进行检测
        results = model(roi)

        # 在原始帧上绘制检测结果
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                label = result.names[box.cls[0].item()]
                confidence = box.conf[0].item()

                # 绘制检测框
                cv2.rectangle(result_frame, (x+x1, y+y1), (x+x2, y+y2), (0, 255, 0), 2)
                cv2.putText(result_frame, f'{label} {confidence:.2f}', (x+x1, y+y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 显示结果
    cv2.imshow('YOLOv8 Detection', result_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

if __name__ == '__main__':
    # 加载模型
    # localization_model = YOLO("yolov8n_people_best.pt")
    # pose_model = YOLOv8Pose(model_path='yolov8n-pose.pt', device='cuda', conf=0.25, iou=0.7)
    pose_model = YOLO("yolov8n-pose.pt")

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
            cv2.namedWindow("Fence Jumping Detection (Pose)_B5-B8", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Fence Jumping Detection (Pose)_B5-B8", 800, 600)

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

            # 指定ROI (x, y, w, h)
            rois = [
                (790, 430, 450, 850),  # 左侧ROI
                (1970, 470, 330, 750), # 右侧ROI
                (1000, 210, 400, 250), # 中间（靠上侧）ROI
            ]

            (x1, y1, w1, h1) = rois[0]
            l_roi = frame[y1:y1+h1, x1:x1+w1]
            (x2, y2, w2, h2) = rois[1]
            r_roi = frame[y2:y2+h2, x2:x2+w2]
            (x3, y3, w3, h3) = rois[2]
            m_roi = frame[y3:y3+h3, x3:x3+w3]

            # 对每个ROI进行检测
            l_result = pose_model(l_roi)
            r_result = pose_model(r_roi)
            m_result = pose_model(m_roi)

            # 合并检测结果
            results = []
            results.extend(l_result)
            results.extend(r_result)
            results.extend(m_result)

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

                        bbox_width = x2 - x1
                        bbox_height = y2 - y1
                        distance = estimate_distance(bbox_width,bbox_height)

                        if is_point_in_polygon(point, l_polygon) == True:
                            current_time = datetime.now()
                            current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                            file_name = output_folder + ("snapshot_{}.png").format(current_time_str)
                            cv2.imwrite(file_name, annotated_frame)
                        elif is_point_in_polygon(point, r_polygon) == True:
                            current_time = datetime.now()
                            current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                            file_name = output_folder + ("snapshot_{}.png").format(current_time_str)
                            cv2.imwrite(file_name, annotated_frame)
                        elif is_point_above_line(point, m_line) == False & (y2-y1 <= 100):
                            current_time = datetime.now()
                            current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                            file_name = output_folder + ("snapshot_{}.png").format(current_time_str)
                            cv2.imwrite(file_name, annotated_frame)
            else:
                annotated_frame = frame

            # cv2.imshow函数中可显示标记过的帧（annotated_frame），也可以显示原始帧（frame）
            cv2.imshow("Fence Jumping Detection (Pose)_B5-B8", annotated_frame)

            # 按下“q”可关闭窗口，终止检测
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    # 释放video capture对象，关闭创建的窗口
    cv2.destroyAllWindows()
    cap.release()
