# python FastDiffSR/visualize_model.py -c FastDiffSR/config/sr_fastdiffsr_infer_x4.json

import argparse
import logging
import os
import sys
import json
import torch
try:
    from torchview import draw_graph
except ImportError:
    print("Error: torchview not found. Please install it using 'pip install torchview graphviz'.")
    sys.exit(1)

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
    
    parser.add_argument('--output', type=str, default='fastdiffsr_architecture')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--depth', type=int, default=3, help='Depth of recursion for the graph')

    args = parser.parse_args()
    
    # Parse config
    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)
    
    # Checkpoint handling
    if args.checkpoint:
        opt['path']['resume_state'] = args.checkpoint
    else:
        opt['path']['resume_state'] = None

    # Setup logger
    Logger.setup_logger(None, opt['path']['log'], 'train', level=logging.INFO, screen=True)

    print("Creating model...")
    # Create model structure
    diffusion = Model.create_model(opt)
    
    # Get UNet (denoise_fn) from the Diffusion wrapper
    netG = diffusion.netG
    if isinstance(netG, torch.nn.DataParallel):
        netG = netG.module
    
    # The architecture we usually want to see is the UNet (the denoise function)
    model_to_viz = netG.denoise_fn
    model_to_viz.eval()
    
    device = diffusion.device
    
    # Inputs for tracing
    image_size = opt['model']['diffusion']['image_size']
    # Input channels: read from config
    in_channel = opt['model']['unet']['in_channel'] 
    
    batch_size = 1
    
    # Create dummy inputs
    # fastdiffsr modules unet forward: forward(self, x, time)
    dummy_input = torch.randn(batch_size, in_channel, image_size, image_size).to(device)
    dummy_time = torch.randn(batch_size, 1).to(device) # Time/Level embedding input
    
    print(f"Generating visualization to {args.output} with depth {args.depth}...")
    
    # draw_graph
    try:
        model_graph = draw_graph(
            model_to_viz, 
            input_data=(dummy_input, dummy_time), 
            graph_name=args.output,
            depth=args.depth, 
            save_graph=True,
            filename=args.output,
            directory='.' 
        )
        print(f"Visualization saved. Check {args.output}.png or {args.output}.gv")
    except Exception as e:
        print(f"Failed to generate graph: {e}")
        print("Note: Ensure graphviz is installed on your system (e.g., 'sudo apt install graphviz').")

if __name__ == "__main__":
    main()
