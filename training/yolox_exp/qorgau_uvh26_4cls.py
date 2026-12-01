"""QORGAU UVH-26 4-class YOLOX-Nano experiment (official trainer)."""

from __future__ import annotations

import os

import torch.nn as nn
from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 0.33
        self.width = 0.25
        self.input_size = (416, 416)
        self.test_size = (416, 416)
        self.random_size = (10, 20)
        self.mosaic_scale = (0.5, 1.5)
        self.mosaic_prob = 0.5
        self.enable_mixup = False
        self.num_classes = 4
        self.max_epoch = int(os.environ.get("QORGAU_MAX_EPOCH", "20"))
        self.class_names = ("car", "motorcycle", "bus", "truck")
        self.data_dir = os.environ.get("QORGAU_DATA_DIR", "datasets/uvh26")
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]

    def get_model(self, sublinear: bool = False):
        def init_yolo(module):
            for item in module.modules():
                if isinstance(item, nn.BatchNorm2d):
                    item.eps = 1e-3
                    item.momentum = 0.03

        if "model" not in self.__dict__:
            from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(
                self.depth, self.width, in_channels=in_channels, act=self.act, depthwise=True
            )
            head = YOLOXHead(
                self.num_classes,
                self.width,
                in_channels=in_channels,
                act=self.act,
                depthwise=True,
            )
            self.model = YOLOX(backbone, head)
        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model
