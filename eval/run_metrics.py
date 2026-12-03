import os
from eval_metrics import (cal_clip,
                              cal_ssim,
                              cal_alexnet,
                              cal_pixcorr,
                              cal_efficientnet,
                              cal_inceptionv3,
                              cal_swav
                              )

import argparse

import torch
from torchvision import transforms
from accelerate import Accelerator
torch.backends.cuda.matmul.allow_tf32 = True
import warnings
warnings.filterwarnings("ignore")




def main(data_path, model_name, mode, use_blur=True):

    accelerator = Accelerator(split_batches=False, mixed_precision="bf16")
    device = accelerator.device
    print("device:",device)

    all_images = torch.load(f"{data_path}/{model_name}_all_gts.pt")
    print(f"all_images {all_images.shape, all_images.max(), all_images.min()}")

    if mode == "enhance":
        all_recons = torch.load(f"{data_path}/{model_name}_all_enhancedrecons.pt")
        print(f"all_recons_enhance {all_recons.shape, all_recons.max(), all_recons.min()}")
    else:
        all_recons = torch.load(f"{data_path}/{model_name}_all_recons.pt")
        print(f"all_recons {all_recons.shape, all_recons.max(), all_recons.min()}")

    imsize = 256
    if all_images.shape[-1] != imsize:
        all_images = transforms.Resize((imsize, imsize))(all_images).float()
    if all_recons.shape[-1] != imsize:
        all_recons = transforms.Resize((imsize, imsize))(all_recons).float()

    blurry_path = f"{data_path}/{model_name}_all_blurryrecons.pt"
    if use_blur and os.path.exists(blurry_path):
        all_blurryrecons = torch.load(blurry_path)
        if all_blurryrecons.shape[-1] != imsize:
            all_blurryrecons = transforms.Resize((imsize, imsize))(all_blurryrecons).float()
        all_recons = all_recons * 0.7 + all_blurryrecons * 0.3
    elif use_blur:
        print(f"\033[93m Blurry recon file not found at {blurry_path}; using unCLIP-only metrics \033[0m")

    print("\033[92m-------- Low-level -------- \033[0m")
    pixcorr_score = cal_pixcorr(all_recons, all_images)
    print(f'\033[92m  {"PixCorr":<15}: {pixcorr_score:.4f} \033[0m')

    ssim_score = cal_ssim(all_recons, all_images)
    print(f'\033[92m  {"SSIM":<15}: {ssim_score:.4f} \033[0m')

    alexnet_2_score, alexnet_5_score = cal_alexnet(all_recons, all_images)
    print(f'\033[92m  {"Alex(2)":<15}: {alexnet_2_score * 100:.2f} \033[0m')
    print(f'\033[92m  {"Alex(5)":<15}: {alexnet_5_score * 100:.2f} \033[0m')




    print("\033[92m-------- High-level -------- \033[0m")
    inceptionv3_score = cal_inceptionv3(all_recons, all_images)
    print(f'\033[92m  {"InceptionV3":<15}: {inceptionv3_score * 100:.2f} \033[0m')

    clip_score = cal_clip(all_recons, all_images)
    print(f'\033[92m  {"CLIP":<15}: {clip_score * 100:.2f} \033[0m')

    efficientnet_score = cal_efficientnet(all_recons, all_images)
    print(f'\033[92m  {"EfficientNet":<15}: {efficientnet_score:.3f} \033[0m')

    swav_score = cal_swav(all_recons, all_images)
    print(f'\033[92m  {"SwAV":<15}: {swav_score:.3f} \033[0m')




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root_dir", type=str, default='EXP',
    )
    parser.add_argument(
        "--exp", type=str, default='', required=True
    )
    parser.add_argument(
        "--mode", type=str, default='', required=False
    )
    parser.add_argument(
        "--use_blur", action=argparse.BooleanOptionalAction, default=True,
        help="blend saved blurry reconstructions into metrics when available",
    )
    parser.add_argument(
        "--ckpt", type=str, default='', required=True
    )
    parser.add_argument(
        "--subj", type=int, default=1,
        help="Validate on which subject?",
    )
    args = parser.parse_args()


    model_name = f'video_subj0{args.subj}'

    data_path = f"{args.root_dir}/exp_{args.exp}/subj_{args.subj}/frames_generated--{args.ckpt}"


    print(f"\033[92m Evaluating results from: {data_path} \033[0m")

    main(data_path=data_path, model_name=model_name, mode=args.mode, use_blur=args.use_blur)
