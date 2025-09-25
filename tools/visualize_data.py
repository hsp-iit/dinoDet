import cv2
from detectron2.config import LazyConfig, instantiate
from detectron2.engine import default_setup, default_argument_parser
from detectron2.data import MetadataCatalog, DatasetCatalog

from data.balloon import get_balloon_dicts


if __name__ == "__main__":
    args = default_argument_parser().parse_args()

    cfg = LazyConfig.load(args.config_file)
    cfg = LazyConfig.apply_overrides(cfg, args.opts)
    default_setup(cfg, args)

    train_loader = instantiate(cfg.dataloader.train)
    for t_l in train_loader:
        for data in t_l:
            image = data["image"].permute(1, 2, 0).numpy()[..., ::-1]
            # TODO draw bbox and segm
            cv2.imshow("image", image)
            key = cv2.waitKey(0)
            if key == ord("q"):
                exit()