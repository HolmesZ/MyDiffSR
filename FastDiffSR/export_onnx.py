# python FastDiffSR/export_onnx.py -c FastDiffSR/config/sr_fastdiffsr_infer_x4.json --checkpoint FastDiffSR/checkpoint/x4/I896896_E196 --output fastdiffsr_unet.onnx

import argparse
import logging
import os
import sys
import json
import torch

# Fix import path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import core.logger as Logger
import model as Model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/sr_fastdiffsr_infer_x4.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_wandb_ckpt', action='store_true')
    parser.add_argument('-log_eval', action='store_true')
    
    parser.add_argument('--output', type=str, default='fastdiffsr_unet.onnx')
    parser.add_argument('--checkpoint', type=str, default=None)

    args = parser.parse_args()
    
    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)

    if args.checkpoint:
        opt['path']['resume_state'] = args.checkpoint
        
    print(f"Loading model from {opt['path']['resume_state']}...")

    # We don't need to log extensively
    Logger.setup_logger(None, opt['path']['log'], 'train', level=logging.INFO, screen=True)

    diffusion = Model.create_model(opt)
    
    # Get UNet
    netG = diffusion.netG
    if isinstance(netG, torch.nn.DataParallel):
        netG = netG.module
    
    unet = netG.denoise_fn
    unet.eval()
    
    device = diffusion.device
    
    # Inputs
    image_size = opt['model']['diffusion']['image_size']
    in_channel = opt['model']['unet']['in_channel'] 
    
    # x: [B, in_channel, H, W]
    # time: [B, 1]
    
    dummy_input = torch.randn(1, in_channel, image_size, image_size).to(device)
    dummy_time = torch.randn(1, 1).to(device)
    
    print(f"Exporting to {args.output}...")
    torch.onnx.export(
        unet,
        (dummy_input, dummy_time),
        args.output,
        export_params=True,
        opset_version=14, 
        do_constant_folding=True,
        input_names=['input', 'time'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'time': {0: 'batch_size'},
            'output': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    )
    print("Export completed.")

if __name__ == "__main__":
    main()
