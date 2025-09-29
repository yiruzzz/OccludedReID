from utils.logger import setup_logger
import random
import torch
import numpy as np
import os
import argparse
from config import cfg_pcl as cfg
from solver.lr_scheduler import WarmupMultiStepLR
from datasets.pcl_dataloader import make_pcl_dataloader
from processor.processor_pcl import train_pcl
from solver.pcl_optimizer import make_pcl_optimizer
from model.model_pcl import make_model

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="/data/zyr/OccludedReID/configs/pcl/market_pcl.yml", help="path to config file", type=str
    )

    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(cfg.SOLVER.SEED)
    
    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    logger = setup_logger("PCL", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(args)
    
    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))
    
    train_loader, val_loader, cluster_loader, num_query, num_classes, camera_num, view_num = make_pcl_dataloader(cfg)
    model = make_model(cfg, num_classes, camera_num=camera_num, view_num=view_num)
    optimizer = make_pcl_optimizer(cfg, model)
    scheduler = WarmupMultiStepLR(optimizer, cfg.SOLVER.STEPS, cfg.SOLVER.GAMMA, cfg.SOLVER.WARMUP_FACTOR,
                                  cfg.SOLVER.WARMUP_ITERS, cfg.SOLVER.WARMUP_METHOD)
    
    train_pcl(
        cfg,
        model,
        train_loader,
        val_loader,
        cluster_loader,
        optimizer,
        scheduler,
        num_query,
        num_classes
    )