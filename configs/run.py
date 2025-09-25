import sys

from detectron2.config import LazyCall as L
from detectron2 import model_zoo


################################################################################
##### The Trainer needs the model, dataloader, optimizer, train and         ####
##### lr_multiplier objects to be defined in the config file.               ####
################################################################################

#### User parameters ###
NUM_EPOCHS = 50
BATCH_SIZE = 4
IMG_SIZE = 640    # assuming square images
FREEZE_AT = 0
USE_SCALE1 = True
OUTPUT_DIR = "./output"
########################

NUM_TRAINING_IMAGES = 62
IMAGES_PER_ITER = BATCH_SIZE
ITERS_PER_EPOCH = (NUM_TRAINING_IMAGES + IMAGES_PER_ITER - 1) // IMAGES_PER_ITER
MAX_ITER = ITERS_PER_EPOCH * NUM_EPOCHS
EVAL_PERIOD = int(0.1 * MAX_ITER)

## Model

import math
from ..backbone.dinov2 import Dinov2
model = model_zoo.get_config("common/models/mask_rcnn_vitdet.py").model
model.backbone.square_pad = IMG_SIZE
model.roi_heads.num_classes = 1     # NOTE balloon dataset has one class
model.backbone.net = L(Dinov2)(
    vit_size="s",
    img_size=IMG_SIZE,       
    freeze_at=FREEZE_AT,
    out_feature="last_blk",
)
if USE_SCALE1:
    SCALE_FACTOR = 1.0
    PATCH_SIZE = 16     # NOTE: must match the value in backbone/dinov2.py
    stride = PATCH_SIZE / SCALE_FACTOR
    scale = 1 / stride 
    fpn_feature_name = math.log2(stride)
    if fpn_feature_name.is_integer():
        fpn_feature_name = f"p{int(fpn_feature_name)}"
    else:
        raise RuntimeError
    model.backbone.scale_factors = (SCALE_FACTOR,)
    model.backbone.top_block = None
    model.proposal_generator.in_features = [fpn_feature_name] 
    model.proposal_generator.head.num_anchors = 15
    model.proposal_generator.anchor_generator.sizes = [[32, 64, 128, 256, 512]]
    model.proposal_generator.anchor_generator.strides = [stride]
    model.roi_heads.box_in_features = [fpn_feature_name]
    model.roi_heads.box_pooler.scales = (scale,)
    model.roi_heads.mask_in_features = [fpn_feature_name]
    model.roi_heads.mask_pooler.scales = (scale,)


## Dataloader

import detectron2.data.transforms as T
from detectron2.evaluation import COCOEvaluator
dataloader = model_zoo.get_config("common/data/coco.py").dataloader
dataloader.train.dataset.names = "balloon_train"
dataloader.train.mapper.augmentations = [
    L(T.ResizeShortestEdge)(
        short_edge_length=sys.maxsize,
        max_size=IMG_SIZE,
        sample_style="choice"
    ),
    L(T.RandomFlip)(horizontal=True),
]
dataloader.train.mapper.image_format = "RGB"
dataloader.train.total_batch_size = BATCH_SIZE
dataloader.test.dataset.names = "balloon_val"
dataloader.test.mapper.augmentations = [
    L(T.ResizeShortestEdge)(
        short_edge_length=sys.maxsize,
        max_size=IMG_SIZE,
        sample_style="choice"
    ),
]
dataloader.evaluator = L(COCOEvaluator)(
    output_dir=OUTPUT_DIR+"/cocoeval",
    dataset_name="${..test.dataset.names}",
)

# Register the balloon dataset
from data.balloon import get_balloon_dicts
from detectron2.data import MetadataCatalog, DatasetCatalog
for d in ["train", "val"]:
    DatasetCatalog.register("balloon_" + d, lambda d=d: get_balloon_dicts("balloon/" + d))
    MetadataCatalog.get("balloon_" + d).set(thing_classes=["balloon"])

## Optimizer

from functools import partial
from detectron2.modeling.backbone.vit import get_vit_lr_decay_rate
optimizer = model_zoo.get_config("common/optim.py").AdamW
optimizer.params.lr_factor_func = partial(get_vit_lr_decay_rate, num_layers=12, lr_decay_rate=0.7)
optimizer.params.overrides = {"pos_embed": {"weight_decay": 0.0}}

## Train

train = model_zoo.get_config("common/train.py").train
train.output_dir = OUTPUT_DIR
train.amp.enabled = True
train.ddp.fp16_compression = True
train.max_iter = MAX_ITER
train.checkpointer.period = EVAL_PERIOD
train.eval_period = EVAL_PERIOD
train.log_period = int(0.2 * ITERS_PER_EPOCH)

## LR schedule

from fvcore.common.param_scheduler import MultiStepParamScheduler
from detectron2.solver import WarmupParamScheduler
LR_MILESTONE_1 = int(0.8 * MAX_ITER)
LR_MILESTONE_2 = int(0.9 * MAX_ITER)
lr_multiplier = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[LR_MILESTONE_1, LR_MILESTONE_2],
        num_updates=MAX_ITER,
    ),
    warmup_length=250 / MAX_ITER,
    warmup_factor=0.001,
)
