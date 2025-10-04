# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import glob
import re

import os.path as osp

from .bases import BaseImageDataset
from collections import defaultdict
import pickle
class PartialReID(BaseImageDataset):
    """
    Partial_ReID
    Reference:
 

    Dataset statistics:
    # identities:  (+1 for background)
    # images:  (train) +  (query) +  (gallery)
    """
    # 数据集文件夹
    dataset_dir = 'partial_reid'
    market_dir = '/data/zyr/datasets/holistic/market'

    def __init__(self, root='', verbose=True, pid_begin = 0, **kwargs):
        super(PartialReID, self).__init__()
        # 数据集文件夹
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.market_dir = osp.join(root, self.market_dir)
        self.train_dir = osp.join(self.market_dir, 'bounding_box_train')
        self.query_dir = osp.join(self.dataset_dir, 'partial_body_images')
        self.gallery_dir = osp.join(self.dataset_dir, 'whole_body_images')

        # 检查所有文件是否存在
        self._check_before_run()
        self.pid_begin = pid_begin
        # 处理文件夹，返回相应的子数据集，是列表，每个元素是一个元组，元组包含文件名、pid、camid
        train = self._process_train_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            print("=> Partial_ReID loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        # 获取各个子数据集的pid, imgs, camid, trackid数量
        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    # 检查所有文件是否存在
    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_train_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        # 用于从文件名中提取pid, camid的正则表达式
        pattern = re.compile(r'([-\d]+)_c(\d)')

        # 从文件名中第一遍提取pid, camid
        pid_container = set()
        for img_path in sorted(img_paths):
            # 对每个文件名正则匹配，返回转换为整数的pid, camid
            pid, _ = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            # 将pid加入pid_container，去重
            pid_container.add(pid)
        # 为每个pid分配一个唯一的数字标签（label），并将 pid 映射到这个标签。
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        # 重新读取文件名，如果relabel，将pid换成数字标签
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1501  # pid == 0 means background
            assert 1 <= camid <= 6
            camid -= 1  # index starts from 0
            if relabel: pid = pid2label[pid]
            # 将（文件名、pid、camid）元组加入dataset列表
            dataset.append((img_path, self.pid_begin + pid, camid, 0))
        return dataset

    # 处理文件夹，返回相应的子数据集
    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        # 用于从文件名中提取pid, camid的正则表达式
        pattern = re.compile(r'([-\d]+)')

        # 从文件名中第一遍提取pid, camid
        pid_container = set()
        for img_path in sorted(img_paths):
            # 对每个文件名正则匹配，返回转换为整数的pid, camid
            pid = int(pattern.search(img_path).group(1))
            if pid == -1: continue  # junk images are just ignored
            # 将pid加入pid_container，去重
            pid_container.add(pid)
        # 为每个pid分配一个唯一的数字标签（label），并将 pid 映射到这个标签。
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        i = 0
        # 重新读取文件名，如果relabel，将pid换成数字标签
        for img_path in sorted(img_paths):
            pid = int(pattern.search(img_path).group(1))
            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1501  # pid == 0 means background
            camid = i
            if relabel: pid = pid2label[pid]
            # 将（文件名、pid、camid）元组加入dataset列表
            dataset.append((img_path, self.pid_begin + pid, camid, 0))
            i = i + 1
        return dataset