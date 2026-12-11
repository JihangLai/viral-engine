# -*- coding: utf-8 -*-
# @Author  : relakkes@gmail.com
# @Time    : 2024/1/14 18:46
# @Desc    : 抖音存储实现类
import asyncio
import csv
import json
import os
import pathlib
from typing import Dict

import aiofiles

from base.base_crawler import AbstractStore
from tools import utils
from var import crawler_type_var

def calculatet_number_of_files(file_store_path: str) -> int:
    """计算数据保存文件的前部分排序数字，支持每次运行代码不写到同一个文件中
    Args:
        file_store_path: 文件存储路径
    Returns:
        文件的数量
    """
    if not os.path.exists(file_store_path):
        return 1

    max_num = 0
    for file_name in os.listdir(file_store_path):
        try:
            num = int(file_name.split("_")[0])
            max_num = max(max_num, num)
        except ValueError:
            continue

    return max_num + 1


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DOUYIN_STORE_PATH = str(PROJECT_ROOT / "data" / "douyin")


class DouyinCsvStoreImplement(AbstractStore):
    csv_store_path: str = DEFAULT_DOUYIN_STORE_PATH
    file_count: int = calculatet_number_of_files(DEFAULT_DOUYIN_STORE_PATH)

    def make_save_file_name(self, store_type: str) -> str:
        return f"{self.csv_store_path}/{self.file_count}_{crawler_type_var.get()}_{store_type}_{utils.get_current_date()}.csv"

    def n_make_save_file_name(self, store_type: str, task_id: str) -> str:
        return f"{self.csv_store_path}/{task_id}_{crawler_type_var.get()}_{store_type}_{utils.get_current_date()}.csv"

    async def n_save_data_to_csv(self, save_item: Dict, store_type: str, task_id: str) -> None:
        pathlib.Path(self.csv_store_path).mkdir(parents=True, exist_ok=True)
        save_file_name = self.n_make_save_file_name(store_type=store_type, task_id=task_id)
        async with aiofiles.open(save_file_name, mode='a+', encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            utils.logger.info(f"aweme_id: {save_item.get('aweme_id')}")
            if await f.tell() == 0:
                await writer.writerow(save_item.keys())
            await writer.writerow(save_item.values())

    async def save_data_to_csv(self, save_item: Dict, store_type: str):
        pathlib.Path(self.csv_store_path).mkdir(parents=True, exist_ok=True)
        save_file_name = self.make_save_file_name(store_type=store_type)
        async with aiofiles.open(save_file_name, mode='a+', encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            utils.logger.info(f"aweme_id: {save_item.get('aweme_id')}")
            if await f.tell() == 0:
                await writer.writerow(save_item.keys())
            await writer.writerow(save_item.values())

    async def store_content(self, content_item: Dict):
        await self.save_data_to_csv(save_item=content_item, store_type="contents")

    async def store_comment(self, comment_item: Dict):
        await self.save_data_to_csv(save_item=comment_item, store_type="comments")

    async def n_store_content(self, content_item: Dict, task_id: str, user_id: str = ""):
        await self.n_save_data_to_csv(save_item=content_item, store_type="contents", task_id=task_id)

    async def n_store_comment(self, comment_item: Dict, task_id: str, user_id: str = ""):
        await self.n_save_data_to_csv(save_item=comment_item, store_type="comments", task_id=task_id)


class DouyinJsonStoreImplement(AbstractStore):
    json_store_path: str = DEFAULT_DOUYIN_STORE_PATH
    lock = asyncio.Lock()
    file_count: int = calculatet_number_of_files(DEFAULT_DOUYIN_STORE_PATH)

    def make_save_file_name(self, store_type: str) -> str:
        return f"{self.json_store_path}/{self.file_count}_{crawler_type_var.get()}_{store_type}_{utils.get_current_date()}.json"

    async def save_data_to_json(self, save_item: Dict, store_type: str):
        pathlib.Path(self.json_store_path).mkdir(parents=True, exist_ok=True)
        save_file_name = self.make_save_file_name(store_type=store_type)
        save_data = []

        async with self.lock:
            if os.path.exists(save_file_name):
                async with aiofiles.open(save_file_name, 'r', encoding='utf-8') as file:
                    save_data = json.loads(await file.read())

            save_data.append(save_item)
            async with aiofiles.open(save_file_name, 'w', encoding='utf-8') as file:
                await file.write(json.dumps(save_data, ensure_ascii=False))

    async def store_content(self, content_item: Dict):
        await self.save_data_to_json(content_item, "contents")

    async def store_comment(self, comment_item: Dict):
        await self.save_data_to_json(comment_item, "comments")
