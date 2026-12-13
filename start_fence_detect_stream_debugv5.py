#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：Fence Jumping Detection (based on v4, newly added reID)
@File    ：start_fence_detect_stream_debugv5.py
"""


print("Starting fence jumping detection (v5), logs will save to \"fence_detect.log\"...")


import os
from demo_config import get_required_env
import sys
# 系统级底层日志信息输出到文件（fence_detect.log），不支持时间戳
log_file = open('fence_detect.log', 'a', buffering=1)
os.dup2(log_file.fileno(), sys.stdout.fileno())
os.dup2(log_file.fileno(), sys.stderr.fileno())

# 需要将Ultralytics加入到环境变量中

# Python程序输出的信息输出到文件（fence_detect.log），支持时间戳
import logging
from logging.handlers import RotatingFileHandler
LOG_FILE = 'fence_detect.log'
LOG_MAX_BYTES = 10 * 1024 * 1024  # 10MB
LOG_BACKUP_COUNT = 1  # 最多保留1个日志文件
handler = RotatingFileHandler(LOG_FILE, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT, encoding='utf-8')
formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
handler.setFormatter(formatter)
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(handler)

# 重定向标准输出/错误到日志
class StreamToLogger(object):
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level
        self.linebuf = ''
    def write(self, buf):
        for line in buf.rstrip().splitlines():
            self.logger.log(self.level, line.rstrip())
    def flush(self):
        pass
sys.stdout = StreamToLogger(root_logger, logging.INFO)
sys.stderr = StreamToLogger(root_logger, logging.ERROR)

import cv2
from ultralytics import YOLO
from datetime import datetime
import requests
import math
import traceback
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


def estimate_distance(bbox_width, bbox_height):
    """
    基于边界框的大小估算距离
    备注：
        1. 为了简化，假定距离和边界框的尺寸成反比
        2. 如果要更加准确的测量距离，需要结合摄像头标定和摄像头详细参数（焦距等）
    """
    focal_length = 1000  # 焦距需要根据相机设定而修改
    known_width = 1.0  # 人体的大约宽度 (单位：米)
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


def determine_pose(keypoints):
    """
    通过关键点判断人体的姿态
    :param keypoints: 关键点坐标和置信度，格式为 [(x1, y1, conf1), (x2, y2, conf2), ...]
    :return: 姿态类别： 'stand'（站立）, 'walk'（行走）, 'jump'（跳跃）, 'unknown'（未知），'翻越'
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
        # """
        # 计算膝盖处的角度（以度为单位），并做数值稳定性保护。
        # 返回 0 表示无法计算（例如向量长度过小）。
        # """
        # # 向量：膝-髋 and 踝-膝
        # v1x, v1y = knee[0] - hip[0], knee[1] - hip[1] # vector1
        # v2x, v2y = ankle[0] - knee[0], ankle[1] - knee[1] #vector2

        # # 点积与模长
        # dot_product = v1x * v2x + v1y * v2y
        # magnitude1 = math.hypot(v1x, v1y)
        # magnitude2 = math.hypot(v2x, v2y)

        # # 防护：如果任何向量长度太小，则不能可靠计算角度
        # eps = 1e-6
        # if magnitude1 <= eps or magnitude2 <= eps:
        #     return 0.0

        # # 计算 cos，防止数值误差导致超出 [-1, 1]
        # cos_theta = dot_product / (magnitude1 * magnitude2)
        # # clamp 到合法范围
        # cos_theta = max(-1.0, min(1.0, cos_theta))

        # # safe acos
        # angle_rad = math.acos(cos_theta)
        # angle_deg = math.degrees(angle_rad)
        # return angle_deg

        """
        计算膝盖处的角度（度），并做数值稳定和异常日志保护。
        返回 0.0 表示无法可靠计算（例如向量长度过小或出现异常）。
        """
        try:
            # 向量：膝-髋 and 踝-膝
            v1x = knee[0] - hip[0]; v1y = knee[1] - hip[1]
            v2x = ankle[0] - knee[0]; v2y = ankle[1] - knee[1]

            # 点积与模长（使用 hypot 更稳健）
            dot_product = v1x * v2x + v1y * v2y
            mag1 = math.hypot(v1x, v1y)
            mag2 = math.hypot(v2x, v2y)

            # 防护：如果任何向量长度太小，则不能可靠计算角度
            eps = 1e-6
            if mag1 <= eps or mag2 <= eps:
                # 记录调试信息（可注释掉以减少日志）
                logging.debug("calculate_knee_angle: tiny magnitude mag1=%s mag2=%s knee=%s hip=%s ankle=%s",
                            mag1, mag2, knee, hip, ankle)
                return 0.0

            # 计算 cos，防止数值误差导致超出 [-1, 1]
            cos_theta = dot_product / (mag1 * mag2)
            cos_theta = max(-1.0, min(1.0, cos_theta))

            # 安全 acos
            angle_rad = math.acos(cos_theta)
            angle_deg = math.degrees(angle_rad)
            return angle_deg

        except Exception as ex:
            # 记录尽可能多的调试信息，方便追踪罕见的数值问题
            logging.error("calculate_knee_angle exception: %s", ex)
            try:
                logging.error("knee=%s hip=%s ankle=%s", knee, hip, ankle)
                # 尝试计算并记录中间量（某些字段可能引发异常）
                v1x = knee[0] - hip[0]; v1y = knee[1] - hip[1]
                v2x = ankle[0] - knee[0]; v2y = ankle[1] - knee[1]
                mag1 = math.hypot(v1x, v1y)
                mag2 = math.hypot(v2x, v2y)
                dot_product = v1x * v2x + v1y * v2y
                cos_theta = None
                if mag1 > 0 and mag2 > 0:
                    cos_theta = dot_product / (mag1 * mag2)
                logging.error("debug values -> mag1=%s mag2=%s dot=%s cos_theta=%s", mag1, mag2, dot_product, cos_theta)
            except Exception:
                logging.error("failed to collect debug values in calculate_knee_angle")
            logging.error(traceback.format_exc())
            return 0.0

    # 简单的姿态判断逻辑
    if left_ankle_conf > 0.5 and right_ankle_conf > 0.5:
        # 在 OpenCV 坐标系中，y 坐标值越大，位置越低
        # 计算左脚角度
        knee_angle_left = calculate_knee_angle(left_knee, left_hip, left_ankle)
        # 计算右脚角度
        knee_angle_right = calculate_knee_angle(right_knee, right_hip, right_ankle)
        # For Debug Use
        print("左脚角度,",knee_angle_left)
        print("右脚角度,",knee_angle_right)

        # 计算脚踝之间的距离
        ankle_distance = abs(left_ankle_x - right_ankle_x)
        # 计算膝盖之间的距离
        knee_distance = abs(left_knee_x - right_knee_x)
        # For Debug Use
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

        # 翻越围栏动作判断
        # 左膝或右膝高于对应髋关节，且该侧脚踝高于另一侧脚踝较多
        knee_raised_thresh = 15  # 膝盖高于髋关节的最小像素差（可根据实际分辨率调整）
        ankle_diff_thresh = 25   # 两脚踝y坐标差阈值

        # 左腿抬高
        if (left_knee_y < left_hip_y - knee_raised_thresh and
            left_ankle_y < right_ankle_y - ankle_diff_thresh):
            return '翻越'

        # 右腿抬高
        if (right_knee_y < right_hip_y - knee_raised_thresh and
            right_ankle_y < left_ankle_y - ankle_diff_thresh):
            return '翻越'

    # 如果以上条件都不满足，返回'unknown'
    return '未知'


def output4reID(frame, x1, y1, x2, y2, i, output_reid_folder):
    """
    将检测到的目标从原始帧中截图并保存到本地文件夹，供后续reID使用
    """
    try:
        # make integer coordinates and clamp to frame bounds
        h_frame, w_frame = frame.shape[:2]
        x1i = max(0, int(round(x1)))
        y1i = max(0, int(round(y1)))
        x2i = min(w_frame, int(round(x2)))
        y2i = min(h_frame, int(round(y2)))

        # skip invalid boxes
        if x2i > x1i + 5 and y2i > y1i + 5:  # require at least 5px in each dim
            # optional: pad box by a few pixels (e.g., 5) but keep within image
            pad = 5
            x1p = max(0, x1i - pad)
            y1p = max(0, y1i - pad)
            x2p = min(w_frame, x2i + pad)
            y2p = min(h_frame, y2i + pad)

            person_crop = frame[y1p:y2p, x1p:x2p]  # HxW BGR

            # filename with timestamp and index
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # ms precision
            reid_name = f"reid_{ts}_p{i}.jpg"
            reid_path = os.path.join(output_reid_folder, reid_name)

            # optional: resize to fixed size for reID models
            person_crop = cv2.resize(person_crop, (64, 128), interpolation=cv2.INTER_LINEAR)

            cv2.imwrite(reid_path, person_crop)
            # debug log
            logging.info("Saved person crop: %s (box: %s,%s,%s,%s)", reid_path, x1p, y1p, x2p, y2p)
        else:
            logging.debug("Skipped tiny/invalid box for person %s: (%s,%s,%s,%s)", i, x1, y1, x2, y2)
    except Exception as ex:
        logging.error("Failed to save reID crop for person %s: %s", i, ex)
        logging.error(traceback.format_exc())


# P.S.
# 打开RTSP视频流
# h265，不需要指定端口号，后面的/h265/ch1/main/av_stream为海康摄像头统一格式
# 202509新摄像头，原始分辨率2560x1440，只能使用子码流，使用主码流会产生找不到POCID的错误，随后程序报错退出
# 202509新摄像头，夜间为红外模式，图像为黑白；之前的摄像头夜间为彩色
# a0: 上方横线报警区域, a1: 左侧报警区域, a2: 右侧报警区域

if __name__ == '__main__':
    print("\n====================================================\n")
    print("v5 Program started...")

    # 开关选项
    visualization = False  # 是否可视化（是否在绘制的视频帧中画出报警区域）
    monitoring = False  # 是否显示实时监控窗口
    upload_to_server = True  # 是否上传到服务器
    mode = "pose_estimation"  # 选择"object_detection" or "pose_estimation"
    enable_distance_estimation = False  # 是否启用距离估算功能（仅在目标检测模式下、仅针对a0报警区域有效，TODO）
    enable_a0_area = False  # 是否启用a0报警区域
    enable_a1_area = True  # 是否启用a1报警区域
    enable_a2_area = True  # 是否启用a2报警区域
    wt = 2 # OpenCV画线的粗细（thickness）
    color = (0, 255, 255) # OpenCV画线的颜色（color）
    enable_reid = True  # 是否启用reID

    # 打印所有配置变量
    print("\n========== Fence Jumping Detection 配置参数 ==========")
    print(f"{'visualization':<28}: {visualization}")
    print(f"{'monitoring':<28}: {monitoring}")
    print(f"{'upload_to_server':<28}: {upload_to_server}")
    print(f"{'mode':<28}: {mode}")
    print(f"{'enable_distance_estimation':<28}: {enable_distance_estimation}")
    print(f"{'enable_a0_area':<28}: {enable_a0_area}")
    print(f"{'enable_a1_area':<28}: {enable_a1_area}")
    print(f"{'enable_a2_area':<28}: {enable_a2_area}")
    print(f"{'wt':<28}: {wt}")
    print(f"{'color':<28}: {color}")
    print(f"{'enable_reid':<28}: {enable_reid}")
    print("====================================================\n")

    # 加载模型
    if mode == "object_detection": # 使用目标检测方法
        model = YOLO("yolov8n_people_best.pt")
    if mode == "pose_estimation": # 使用姿态估计方法
        model = YOLO("yolov8n-pose.pt")

    # 创建输出文件夹 & 定义上传服务器地址
    output_folder = 'output/'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    output_reid_folder = 'output4reID/'
    if not os.path.exists(output_reid_folder):
        os.makedirs(output_reid_folder)
    upload_url = get_required_env("FENCE_UPLOAD_URL")

    # 打开RTSP视频流
    rtsp_url = get_required_env("FENCE_RTSP_URL")
    vid = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    ret = True
    fps = vid.get(cv2.CAP_PROP_FPS)
    width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sizes = (width, height)
    if width != 2560:
        norm_x = 640 / 2560.0 # 归一化系数，用于适配分辨率640x360（子码流）
    else:
        norm_x = 1.0 # 归一化系数，用于适配分辨率2560x1440（主码流）
        wt = 10 # 分辨率2560x1440下线条粗细需要加粗
    if height != 1440: # 归一化系数，用于适配分辨率640x360（子码流）
        norm_y = 360 / 1440.0
    else:
        norm_y = 1.0
        wt = 10

    # 视频帧每隔n帧（interval变量）刷新一次
    cnt = 0
    interval = 6 # n帧

    # 设定Region of Interest (ROI)区域（尚未启用）
    rois = [
            (120, 0, 400, 360),  # ROI，将画面左右侧的树木屏蔽掉，否则有可能被误识别成人体关键点
    ]

    if monitoring == True:
        cv2.namedWindow("Fence Jumping Detection_B5-B8", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Fence Jumping Detection_B5-B8", 800, 600)

    # 循环视频流的每一帧
    while ret:
        ret = vid.grab()  # go to next pointer, no read to memory
        cnt += 1
        if cnt % interval == 0:
            ret, frame = vid.retrieve() # read to memory
            original_frame = frame.copy() # for reID crop
            # For debug only: confirm resolution
            # if not ret or frame is None:
            #     print("retrieve failed")
            # else:
            #     h, w = frame.shape[:2]
            #     print("frame shape:", w, "x", h)

            # 定义报警区域
            # BGR, red: (0, 0, 255)
            # BGR, yellow: (0, 255, 255)
            # [报警区域设置]上方横线报警区域a0
            a0x1 = int(690 * norm_x) # 左端点
            a0y1 = int(170 * norm_y)
            a0x2 = int(1500 * norm_x) # 右端点
            a0y2 = int(250 * norm_y)
            if visualization == True:
                frame = draw_line(frame, color, wt, a0x1, a0y1, a0x2, a0y2)

            # [报警区域设置]左侧报警区域a1（l_polygon）
            a1rx1, a1ry1 = int(1000 * norm_x), int(1000 * norm_y) # 右下角
            a1lx1, a1ly1 = int(670 * norm_x), int(850 * norm_y) # 左上角
            a1lx2, a1ly2 = int(700 * norm_x), int(1010 * norm_y) # 左下角
            a1rx2, a1ry2 = int(1000 * norm_x), int(820 * norm_y) # 右上角
            if visualization == True:
                frame = draw_line(frame, color, wt, a1rx1, a1ry1, a1rx2, a1ry2) # 右纵
                frame = draw_line(frame, color, wt, a1rx1, a1ry1, a1lx2, a1ly2) # 下横
                frame = draw_line(frame, color, wt, a1lx1, a1ly1, a1lx2, a1ly2) # 左纵
                frame = draw_line(frame, color, wt, a1lx1, a1ly1, a1rx2, a1ry2) # 上横

            # [报警区域设置]右侧报警区域a2（r_polygon）(注：人员自台阶由下向上且使用右侧闸机口时误报较多，检测框不会框住全部人体，导致进入报警区域，待优化)
            a2rx1, a2ry1 = int(1980 * norm_x), int(900 * norm_y) # 右下角
            a2lx1, a2ly1 = int(1750 * norm_x), int(910 * norm_y) # 左下角
            a2lx2, a2ly2 = int(1770 * norm_x), int(750 * norm_y) # 左上角
            a2rx2, a2ry2 = int(2000 * norm_x), int(690 * norm_y) # 右上角
            if visualization == True:
                frame = draw_line(frame, color, wt, a2rx1, a2ry1, a2rx2, a2ry2) # 右纵
                frame = draw_line(frame, color, wt, a2rx1, a2ry1, a2lx1, a2ly1) # 下横
                frame = draw_line(frame, color, wt, a2lx2, a2ly2, a2lx1, a2ly1) # 左纵
                frame = draw_line(frame, color, wt, a2lx2, a2ly2, a2rx2, a2ry2) # 上横

            # 在窗口中绘制视频帧
            if monitoring == True:
                cv2.imshow("Fence Jumping Detection_B5-B8",frame)

            # object detection模式
            if mode == "object_detection":
                # 对每一帧进行检测
                results = model(frame)

                # 设置置信度
                confidence_threshold = 0.6

                # 根据置信度分数筛选检测结果
                filtered_results = []
                for result in results:
                    filtered_boxes = [box for box in result.boxes if box.conf >= confidence_threshold]
                    if filtered_boxes:
                        result.boxes = filtered_boxes
                        filtered_results.append(result)

                # 如果有检测结果（无人出现即为没有检测结果），则绘制检测框并进行区域判断
                if filtered_results:
                    annotated_frame = filtered_results[0].plot()
                    for result in filtered_results:
                        for box in result.boxes:
                            x1, y1, x2, y2 = box.xyxy[0]  # 获取检测框的坐标（左上（x1, y1）和右下（x2, y2））
                            foot_point = ((int(x1)+int(x2))/2, int(y2))
                            # 报警区域定义
                            m_line = [[a0x1, a0y1], [a0x2, a0y2]] # [左端点, 右端点]
                            l_polygon = [(a1lx1, a1ly1), (a1lx2, a1ly2), (a1rx1, a1ry1), (a1rx2, a1ry2)] # [左上角，左下角，右下角，右上角]
                            r_polygon = [(a2lx2, a2ly2), (a2lx1, a2ly1), (a2rx1, a2ry1), (a2rx2, a2ry2)] # [左上角，左下角，右下角，右上角]

                            # a1区域报警 --> 逻辑：启用a1区域报警开关 & 人脚点在a1区域内
                            if enable_a1_area & (is_point_in_polygon(foot_point, l_polygon) == True):
                                current_time = datetime.now()
                                current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                                file_name = output_folder + ("od_snapshot_{}.png").format(current_time_str)
                                cv2.imwrite(file_name, annotated_frame)
                                if upload_to_server == False:
                                    continue
                                file_path = "./output/od_snapshot_" + current_time_str + ".png"
                                with open(file_path, "rb") as file:
                                    headers = {
                                        "Authorization": get_required_env("FENCE_API_TOKEN")
                                    }
                                    files = {
                                        "file": (file_path, file, "application/octet-stream")
                                    }
                                    response = requests.post(upload_url, headers=headers, files=files)
                                print("[a1 area] [od] Fence Jumping Detected! Image uploaded to server.")
                                # For Debug Only: check response from server
                                # print(response.status_code)
                                # print(response.json())
                            # a2区域报警 --> 逻辑：启用a2区域报警开关 & 人脚点在a2区域内
                            elif enable_a2_area & (is_point_in_polygon(foot_point, r_polygon) == True):
                                current_time = datetime.now()
                                current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                                file_name = output_folder + ("od_snapshot_{}.png").format(current_time_str)
                                cv2.imwrite(file_name, annotated_frame)
                                if upload_to_server == False:
                                    continue
                                file_path = "./output/od_snapshot_" + current_time_str + ".png"
                                with open(file_path, "rb") as file:
                                    headers = {
                                        "Authorization": get_required_env("FENCE_API_TOKEN")
                                    }
                                    files = {
                                        "file": (file_path, file, "application/octet-stream")
                                    }
                                    response = requests.post(upload_url, headers=headers, files=files)
                                print("[a2 area] [od] Fence Jumping Detected! Image uploaded to server.")
                            # a0区域报警 --> 逻辑：启用a0区域报警开关 & 人脚点在a0区域上方 & 检测框高度(y2-y1)小于等于150像素
                            elif enable_a0_area & (is_point_above_line(foot_point, m_line) == False) & (y2-y1 <= 150):
                                # 由于OpenCV坐标系和正常坐标系相反，这里应该是结果为False表示在横线上方
                                # 目前利用检测框的高度(y2-y1)来辅助判断，避免误报；尚未加入人体距离摄像头的距离判定（摄像头焦距未知，因此尚未启用estimate_distance函数）
                                current_time = datetime.now()
                                current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                                file_name = output_folder + ("od_snapshot_{}.png").format(current_time_str)
                                cv2.imwrite(file_name, annotated_frame)
                                if upload_to_server == False:
                                    continue
                                file_path = "./output/od_snapshot_" + current_time_str + ".png"
                                with open(file_path, "rb") as file:
                                    headers = {
                                        "Authorization": get_required_env("FENCE_API_TOKEN")
                                    }
                                    files = {
                                        "file": (file_path, file, "application/octet-stream")
                                    }
                                    response = requests.post(upload_url, headers=headers, files=files)
                                print("[a0 area] [od] Fence Jumping Detected! Image uploaded to server.")
                else:
                    annotated_frame = frame # 无人出现即渲染原始帧

                # cv2.imshow函数中可显示标记过的帧（annotated_frame），也可以显示原始帧（frame）
                if monitoring == True:
                    cv2.imshow("Fence Jumping Detection_B5-B8", annotated_frame)


            # pose estimation模式
            if mode == "pose_estimation":
                # 对每一帧进行检测
                results = model(frame)

                # 设置置信度
                confidence_threshold = 0.6

                # 根据置信度分数筛选检测结果
                filtered_results = []
                for result in results:
                    filtered_boxes = [box for box in result.boxes if box.conf >= confidence_threshold]
                    if filtered_boxes:
                        result.boxes = filtered_boxes
                        filtered_results.append(result)

                # 如果有检测结果（无人出现即为没有检测结果），则绘制检测框并进行区域判断
                if filtered_results:
                    annotated_frame = filtered_results[0].plot()
                    for result in filtered_results:
                        boxes = result.boxes  # shape: (n, 4)，n 为人数
                        keypoints_xy = result.keypoints.xy  # shape: (n, 17, 2)
                        keypoints_conf = result.keypoints.conf  # shape: (n, 17)

                        # 遍历每个人
                        for i in range(len(boxes)):
                            # 获取第 i 个人的检测框坐标
                            x1, y1, x2, y2 = boxes[i].xyxy[0]
                            foot_point = ((int(x1)+int(x2))/2, int(y2))

                            # 获取第 i 个人的关键点坐标和置信度
                            person_keypoints_xy = keypoints_xy[i]  # shape: (17, 2)，每个关键点的 (x, y)
                            person_keypoints_conf = keypoints_conf[i]  # shape: (17,)，每个关键点的置信度

                            # 组合成列表或字典，便于后续处理
                            keypoints = [
                                (person_keypoints_xy[j][0], person_keypoints_xy[j][1], person_keypoints_conf[j])
                                for j in range(17)
                            ]

                            # For Debug Only: print box and keypoints
                            # print(f"Person {i}: Box = ({x1}, {y1}, {x2}, {y2}), Keypoints = {keypoints}")

                            # 判断姿态
                            pose = determine_pose(keypoints)
                            # [这部分代码暂时无效] 验证 keypoints 是否数值合法（finite），避免 NaN/Inf 导致后续 math 错误
                            # valid_kpts = True
                            # for (kx, ky, kc) in keypoints:
                            #     if not (isinstance(kx, (int, float)) and isinstance(ky, (int, float)) and isinstance(kc, (int, float))):
                            #         valid_kpts = False
                            #         break
                            #     if not (math.isfinite(kx) and math.isfinite(ky) and math.isfinite(kc)):
                            #         valid_kpts = False
                            #         break

                            # if not valid_kpts:
                            #     logging.error("Invalid keypoints for person %s: %s -- skipping pose calc", i, keypoints)
                            #     pose = '未知'  # 或者 continue 跳过该人的后续报警逻辑
                            # else:
                            #     try:
                            #         pose = determine_pose(keypoints)
                            #     except Exception as ex:
                            #         logging.error("determine_pose raised exception for person %s: %s", i, ex)
                            #         logging.error("keypoints: %s", keypoints)
                            #         logging.error(traceback.format_exc())
                            #         pose = '未知'
                            # For Debug Only: print pose
                            print(f"Person {i} pose: {pose}")

                            # 报警区域定义
                            m_line = [[a0x1, a0y1], [a0x2, a0y2]] # [左端点, 右端点]
                            l_polygon = [(a1lx1, a1ly1), (a1lx2, a1ly2), (a1rx1, a1ry1), (a1rx2, a1ry2)] # [左上角，左下角，右下角，右上角]
                            r_polygon = [(a2lx2, a2ly2), (a2lx1, a2ly1), (a2rx1, a2ry1), (a2rx2, a2ry2)] # [左上角，左下角，右下角，右上角]

                            # a1区域报警 --> 逻辑：启用a1区域报警开关 & 人脚点在a1区域内 & 人体姿态非站立或行走
                            if (pose not in ['行走', '站立']) and (is_point_in_polygon(foot_point, l_polygon) == True):
                                # 全部的姿态有：['站立', '行走', '跳跃', '未知']，不是站立或者行走同时foot point在报警区域中即为翻越围栏
                                current_time = datetime.now()
                                current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                                file_name = output_folder + ("pose_snapshot_{}.png").format(current_time_str)
                                cv2.imwrite(file_name, annotated_frame)
                                if enable_reid == True:
                                    output4reID(original_frame, x1, y1, x2, y2, i, output_reid_folder) # 供后续reID使用
                                if upload_to_server == False:
                                    continue
                                file_path = "./output/pose_snapshot_" + current_time_str + ".png"
                                with open(file_path, "rb") as file:
                                    headers = {
                                        "Authorization": get_required_env("FENCE_API_TOKEN")
                                    }
                                    files = {
                                        "file": (file_path, file, "application/octet-stream")
                                    }
                                    response = requests.post(upload_url, headers=headers, files=files)
                                print("[a1 area] [pose] Fence Jumping Detected! Image uploaded to server.")
                            # a2区域报警 --> 逻辑：启用a2区域报警开关 & 人脚点在a2区域内 & 人体姿态非站立或行走
                            elif (pose not in ['行走', '站立']) and (is_point_in_polygon(foot_point, r_polygon) == True):
                                current_time = datetime.now()
                                current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                                file_name = output_folder + ("pose_snapshot_{}.png").format(current_time_str)
                                cv2.imwrite(file_name, annotated_frame)
                                if enable_reid == True:
                                    output4reID(original_frame, x1.item(), y1.item(), x2.item(), y2.item(), i, output_reid_folder) # 供后续reID使用
                                if upload_to_server == False:
                                    continue
                                file_path = "./output/pose_snapshot_" + current_time_str + ".png"
                                with open(file_path, "rb") as file:
                                    headers = {
                                        "Authorization": get_required_env("FENCE_API_TOKEN")
                                    }
                                    files = {
                                        "file": (file_path, file, "application/octet-stream")
                                    }
                                    response = requests.post(upload_url, headers=headers, files=files)
                                print("[a2 area] [pose] Fence Jumping Detected! Image uploaded to server.")
                            # a0区域报警 --> 逻辑：启用a0区域报警开关 & 人脚点在a0区域上方 & 人体姿态非站立或行走 & 检测框高度(y2-y1)小于等于150像素
                            elif (pose not in ['行走', '站立']) and (is_point_above_line(foot_point, m_line) == False) and (y2-y1 <= 150):
                                # 目前利用检测框的高度(y2-y1)来辅助判断，避免误报；尚未加入人体距离摄像头的距离判定（尚未使用estimate_distance函数）
                                current_time = datetime.now()
                                current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                                file_name = output_folder + ("pose_snapshot_{}.png").format(current_time_str)
                                cv2.imwrite(file_name, annotated_frame)
                                if enable_reid == True:
                                    output4reID(original_frame, x1, y1, x2, y2, i, output_reid_folder) # 供后续reID使用
                                if upload_to_server == False:
                                    continue
                                file_path = "./output/pose_snapshot_" + current_time_str + ".png"
                                with open(file_path, "rb") as file:
                                    headers = {
                                        "Authorization": get_required_env("FENCE_API_TOKEN")
                                    }
                                    files = {
                                        "file": (file_path, file, "application/octet-stream")
                                    }
                                    response = requests.post(upload_url, headers=headers, files=files)
                                print("[a0 area] [pose] Fence Jumping Detected! Image uploaded to server.")

                        # kpts_xy = result.keypoints.xy  # shape: [num_person, num_kpts, 2]
                        # kpts_conf = result.keypoints.conf  # shape: [num_person, num_kpts]
                        # boxes = result.boxes  # shape: [num_person, 4]
                        # for i in range(kpts_xy.shape[0]):  # 遍历每个人
                        #     x1, y1, x2, y2 = boxes[i].xyxy[0]  # 获取第i个人的检测框坐标
                        #     foot_point = ((int(x1)+int(x2))/2, int(y2))
                        #     m_line = [[a0x1, a0y1], [a0x2, a0y2]] # [左端点, 右端点]
                        #     l_polygon = [(a1lx1, a1ly1), (a1lx2, a1ly2), (a1rx1, a1ry1), (a1rx2, a1ry2)] # [左上角，左下角，右下角，右上角]
                        #     r_polygon = [(a2lx2, a2ly2), (a2lx1, a2ly1), (a2rx1, a2ry1), (a2rx2, a2ry2)] # [左上角，左下角，右下角，右上角]
                        #     keypoints = []
                        #     for j in range(kpts_xy.shape[1]):
                        #         x, y = kpts_xy[i, j]
                        #         conf = kpts_conf[i, j]
                        #         keypoints.append((float(x), float(y), float(conf)))
                        #     pose = determine_pose(keypoints)
                        #     # For Debug Only: print pose
                        #     print(f"Person {i} pose: {pose}")
                        #     # 只要有一个人满足条件，就保存并上传图片
                        #     if (pose not in ['行走', '站立', '未知']) and (is_point_in_polygon(foot_point, l_polygon) == True):
                        #         # 全部的姿态有：['站立', '行走', '跳跃', '未知']，不是站立或者行走同时foot point在报警区域中即为翻越围栏
                        #         current_time = datetime.now()
                        #         current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                        #         file_name = output_folder + ("pose_snapshot_{}.png").format(current_time_str)
                        #         cv2.imwrite(file_name, annotated_frame)
                        #         if upload_to_server == False:
                        #             continue
                        #         file_path = "./output/pose_snapshot_" + current_time_str + ".png"
                        #         with open(file_path, "rb") as file:
                        #             headers = {
                        #             }
                        #             files = {
                        #                 "file": (file_path, file, "application/octet-stream")
                        #             }
                        #             response = requests.post(upload_url, headers=headers, files=files)
                        #     elif (pose not in ['行走', '站立', '未知']) and (is_point_in_polygon(foot_point, r_polygon) == True):
                        #         current_time = datetime.now()
                        #         current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                        #         file_name = output_folder + ("pose_snapshot_{}.png").format(current_time_str)
                        #         cv2.imwrite(file_name, annotated_frame)
                        #         if upload_to_server == False:
                        #             continue
                        #         file_path = "./output/pose_snapshot_" + current_time_str + ".png"
                        #         with open(file_path, "rb") as file:
                        #             headers = {
                        #             }
                        #             files = {
                        #                 "file": (file_path, file, "application/octet-stream")
                        #             }
                        #             response = requests.post(upload_url, headers=headers, files=files)
                        #     elif (pose not in ['行走', '站立', '未知']) and (is_point_above_line(foot_point, m_line) == False) and (y2-y1 <= 150):
                        #         # 目前利用检测框的高度(y2-y1)来辅助判断，避免误报；尚未加入人体距离摄像头的距离判定（尚未使用estimate_distance函数）
                        #         current_time = datetime.now()
                        #         current_time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
                        #         file_name = output_folder + ("pose_snapshot_{}.png").format(current_time_str)
                        #         cv2.imwrite(file_name, annotated_frame)
                        #         if upload_to_server == False:
                        #             continue
                        #         file_path = "./output/pose_snapshot_" + current_time_str + ".png"
                        #         with open(file_path, "rb") as file:
                        #             headers = {
                        #             }
                        #             files = {
                        #                 "file": (file_path, file, "application/octet-stream")
                        #             }
                        #             response = requests.post(upload_url, headers=headers, files=files)

                else:
                    annotated_frame = frame # 无人出现即渲染原始帧

                # cv2.imshow函数中可显示标记过的帧（annotated_frame），也可以显示原始帧（frame）
                if monitoring == True:
                    cv2.imshow("Fence Jumping Detection_B5-B8", annotated_frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    # 释放video capture对象，关闭创建的窗口
    cv2.destroyAllWindows()
    cap.release()
