import os
from config import cfg_pcl as cfg
import argparse
from datasets.pcl_dataloader import make_pcl_dataloader
# from processor.processor_pcl import do_inference
from processor.processor_pcl_text import do_inference
from solver.pcl_optimizer import make_pcl_optimizer
from model.model_pcl import make_model
from utils.logger import setup_logger
from model.make_model_clipreid import make_model as make_text_model

import torch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="configs/pcl/occ_duke.yml", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("PCL", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    train_loader, val_loader, cluster_loader, num_query, num_classes, camera_num, view_num = make_pcl_dataloader(cfg)

    model = make_model(cfg, num_classes, camera_num=camera_num, view_num=view_num)
    model.load_param('/data/zyr/OccludedReID/logs/vit_pcl/occ_duke/ViT-B-16_60.pth')
    
    # model_text = make_text_model(cfg, num_classes, camera_num=camera_num, view_num=view_num)
    # model_text.load_param('/data/zyr/OccludedReID/logs/vit_clipreid/cuhk03/ViT-B-16_60.pth')
    # model.load_state_dict(torch.load('/home/guyannian/zyr/clipreid/logs/market/clipreid/ViT-B-16_60.pth'), strict=False)

   
    do_inference(cfg,
                model,
                val_loader,
                num_query)


