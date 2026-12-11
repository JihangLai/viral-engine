# -*- coding: utf-8 -*-
# @Author  : relakkes@gmail.com
# @Time    : 2023/12/2 12:52
# @Desc    : 时间相关的工具函数

import time
from datetime import datetime, timedelta, timezone


def get_current_timestamp() -> int:
    """
    获取当前的时间戳(13 位)：1701493264496
    :return:
    """
    return int(time.time() * 1000)


def get_eighth_day_midnight_timestamp() -> int:
    # 获取当前时间
    now = datetime.now()

    # 计算次日的日期
    next_day = now + timedelta(days=1)

    # 获取次日的0点
    next_day_midnight = datetime.combine(next_day, datetime.min.time())

    # 计算第八天的0点
    eighth_day_midnight = next_day_midnight + timedelta(days=7)

    # 转换为时间戳（毫秒级别）
    return int(eighth_day_midnight.timestamp() * 1000)


def get_one_month_later_midnight_timestamp() -> int:
    """
    获取一个月后的0点时间戳
    :return: 一个月后0点的时间戳（毫秒级别）
    """
    # 获取当前时间戳
    current_timestamp = get_current_timestamp()
    
    # 使用add_months函数添加一个月
    one_month_later_timestamp = add_months(current_timestamp, 1)
    
    return one_month_later_timestamp


def get_deadline_timestamp(date_str: str) -> int:
    """
    获取指定日期截止到当天的0点的时间戳，精确到毫秒
    :param date_str: 指定日期字符串，例如'2024-08-30'
    :return: 时间戳，精确到毫秒
    """
    try:
        # 解析日期字符串并转换为datetime对象
        format_str = "%Y-%m-%d"
        dt = datetime.strptime(date_str, format_str)

        # 加一天并设置时间为0点0分0秒
        next_day = dt + timedelta(days=1)
        next_day = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0)

        # 转换为时间戳并精确到毫秒
        timestamp = int(next_day.timestamp() * 1000)
        return timestamp
    except Exception as e:
        print(f"Error: {e}")
        return 0

def get_current_time() -> str:
    """
    获取当前的时间：'2023-12-02 13:01:23'
    :return:
    """
    return time.strftime('%Y-%m-%d %X', time.localtime())


def get_current_date() -> str:
    """
    获取当前的日期：'2023-12-02'
    :return:
    """
    return time.strftime('%Y-%m-%d', time.localtime())


def get_time_str_from_unix_time(unixtime):
    """
    unix 整数类型时间戳  ==> 字符串日期时间
    :param unixtime:
    :return:
    """
    if int(unixtime) > 1000000000000:
        unixtime = int(unixtime) / 1000
    return time.strftime('%Y-%m-%d %X', time.localtime(unixtime))


def get_date_str_from_unix_time(unixtime):
    """
    unix 整数类型时间戳  ==> 字符串日期
    :param unixtime:
    :return:
    """
    if int(unixtime) > 1000000000000:
        unixtime = int(unixtime) / 1000
    return time.strftime('%Y-%m-%d', time.localtime(unixtime))


def get_unix_time_from_time_str(time_str):
    """
    字符串时间 ==> unix 整数类型时间戳，精确到秒
    :param time_str:
    :return:
    """
    try:
        format_str = "%Y-%m-%d %H:%M:%S"
        tm_object = time.strptime(str(time_str), format_str)
        return int(time.mktime(tm_object))
    except Exception as e:
        return 0
    pass


def get_unix_timestamp():
    return int(time.time())


def rfc2822_to_china_datetime(rfc2822_time):
    # 定义RFC 2822格式
    rfc2822_format = "%a %b %d %H:%M:%S %z %Y"

    # 将RFC 2822时间字符串转换为datetime对象
    dt_object = datetime.strptime(rfc2822_time, rfc2822_format)

    # 将datetime对象的时区转换为中国时区
    dt_object_china = dt_object.astimezone(timezone(timedelta(hours=8)))
    return dt_object_china


def rfc2822_to_timestamp(rfc2822_time):
    # 定义RFC 2822格式
    rfc2822_format = "%a %b %d %H:%M:%S %z %Y"

    # 将RFC 2822时间字符串转换为datetime对象
    dt_object = datetime.strptime(rfc2822_time, rfc2822_format)

    # 将datetime对象转换为UTC时间
    dt_utc = dt_object.replace(tzinfo=timezone.utc)

    # 计算UTC时间对应的Unix时间戳
    timestamp = int(dt_utc.timestamp())

    return timestamp


def add_months(timestamp, months):
    date = datetime.fromtimestamp(timestamp / 1000.0)
    month = date.month - 1 + months
    year = int(date.year + month / 12)
    month = month % 12 + 1
    day = min(date.day, [31, 29 if year % 4 == 0 and not year % 100 == 0 or year % 400 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1])
    return int(time.mktime(datetime(year, month, day).timetuple()) * 1000)


if __name__ == '__main__':
    # 示例用法
    _rfc2822_time = "Sat Dec 23 17:12:54 +0800 2023"
    print(rfc2822_to_china_datetime(_rfc2822_time))
