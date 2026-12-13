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

polygon = [(1, 1), (1, 4), (3, 3), (4, 1)]
point = (3, 1)
print(is_point_in_polygon(point, polygon))