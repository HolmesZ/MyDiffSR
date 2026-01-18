import torch
import data as Data
import model as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from core.wandb_logger import WandbLogger
from tensorboardX import SummaryWriter
import os
import numpy as np
import time
# from skimage.measure import compare_mse
# from skimage.measure import compare_psnr
# from skimage.measure import compare_ssim

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="config/sr_fastdiffsr_infer_x4.json",
        help="JSON file for configuration",
    )
    parser.add_argument(
        "-p",
        "--phase",
        type=str,
        choices=["val"],
        help="val(generation)",
        default="val",
    )
    parser.add_argument("-gpu", "--gpu_ids", type=str, default=None)
    parser.add_argument("-debug", "-d", action="store_true")
    parser.add_argument("-enable_wandb", action="store_true")
    parser.add_argument("-log_infer", action="store_true")

    # 解析命令行参数并加载配置文件
    args = parser.parse_args()
    opt = Logger.parse(args)
    # Convert to NoneDict, which return None for missing key.
    opt = Logger.dict_to_nonedict(opt)

    # logging
    # 启用 cuDNN 加速库
    torch.backends.cudnn.enabled = True
    # 启用 cuDNN 自动调优
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(
        None, opt["path"]["log"], "train", level=logging.INFO, screen=True
    )
    Logger.setup_logger("val", opt["path"]["log"], "val", level=logging.INFO)
    logger = logging.getLogger("base")
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt["path"]["tb_logger"])

    # Initialize WandbLogger
    if opt["enable_wandb"]:
        wandb_logger = WandbLogger(opt)
    else:
        wandb_logger = None

    # dataset，infer 只用到 val 相关配置
    for phase, dataset_opt in opt["datasets"].items():
        if phase == "val":
            val_set = Data.create_dataset(dataset_opt, phase)
            val_loader = Data.create_dataloader(val_set, dataset_opt, phase)
    logger.info("Initial Dataset Finished")

    # model
    # 初始化扩散模型
    diffusion = Model.create_model(opt)
    logger.info("Initial Model Finished")

    diffusion.set_new_noise_schedule(
        opt["model"]["beta_schedule"]["val"], schedule_phase="val"
    )

    logger.info("Begin Model Inference.")
    # 初始化步骤及统计变量
    current_step = 0
    current_epoch = 0
    idx = 0
    test_times = []

    result_path = "{}".format(opt["path"]["results"])
    os.makedirs(result_path, exist_ok=True)
    # 遍历验证数据加载器进行推理
    for _, val_data in enumerate(val_loader):
        idx += 1
        # 喂入数据
        diffusion.feed_data(val_data)
        tic = time.time()
        # continous: 控制是否返回整个扩散采样过程的“中间结果序列”，而不是只返回最终的超分辨结果。
        diffusion.test(continous=True)
        toc = time.time()
        test_times.append(toc - tic)

        # 获取当前的可视化结果（HR, LR, SR等）
        visuals = diffusion.get_current_visuals()

        hr_img = Metrics.tensor2img(visuals["HR"])  # uint8
        fake_img = Metrics.tensor2img(visuals["INF"])  # uint8

        # single: 逐帧保存中间过程；grid: 保存最后一帧
        # 这里设置为 'single' 模式，将保存扩散过程中的所有采样步图像
        sr_img_mode = "single"
        if sr_img_mode == "single":
            # single img series
            sr_img = visuals["SR"]  # uint8
            sample_num = sr_img.shape[0]
            for iter in range(0, sample_num):
                Metrics.save_img(
                    Metrics.tensor2img(sr_img[iter]),
                    "{}/{}_{}_sr_{}.png".format(result_path, current_step, idx, iter),
                )
        else:
            # grid img
            sr_img = Metrics.tensor2img(visuals["SR"])  # uint8
            # name_ = sr_img.split('.')[0]
            # Metrics.save_img(
            #     sr_img, '{}/{}_{}_sr_process.png'.format(result_path, current_step, idx))

            Metrics.save_img(
                Metrics.tensor2img(visuals["SR"][-1]),
                "{}/{}_{}_sr.png".format(result_path, current_step, idx),
            )

            # Metrics.save_img(
            # Metrics.tensor2img(visuals['SR'][-1]), '{}/{}.tif'.format(result_path, name_))

        # Metrics.save_img(
        #     hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))
        # Metrics.save_img(
        #     fake_img, '{}/{}_{}_inf.png'.format(result_path, current_step, idx))

        avg_test_time = np.mean(test_times)
        logger.info("average test time: %0.6e" % (avg_test_time))

        if wandb_logger and opt["log_infer"]:
            wandb_logger.log_eval_data(
                fake_img, Metrics.tensor2img(visuals["SR"][-1]), hr_img
            )

    if wandb_logger and opt["log_infer"]:
        wandb_logger.log_eval_table(commit=True)
