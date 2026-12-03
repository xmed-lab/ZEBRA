import os
import sys
# SDXL unCLIP requires code from https://github.com/Stability-AI/generative-models/tree/main
sys.path.append('generative_models/')
import argparse
import numpy as np
from tqdm import tqdm
import gc
import warnings
import wandb
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPImageEmbedder, FrozenOpenCLIPEmbedder2
from model.ZEBRA_Model import (ZEBRA, CLIPProj, fMRIBackbone, PriorNetwork, BrainDiffusionPrior, BlurryReconDecoder)
torch.backends.cuda.matmul.allow_tf32 = True
import torch.nn.functional as F
import utils
from einops import rearrange
from diffusers import AutoencoderKL
from data_loader.dataset import NSD_ImageDataset



def save_ckpt(tag, epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs):
    ckpt_path = outdir+f'/{tag}.pth'
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        compatibility = {
            'projector_layout': 'v4_legacy',
            'stage1_condition_supervision': 'mixco_nce_v1' if args.pretrain else None,
            'stage1_invariant_gradient_layout': 'full_gradient_v454_v1' if args.pretrain else None,
            'stage1_grl_schedule': 'fixed_1.0' if args.pretrain else None,
            'data_dir': os.path.abspath(args.data_dir),
        }
        torch.save({
            'epoch': epoch,
            'model_state_dict': unwrapped_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'train_losses': losses,
            'test_losses': test_losses,
            'lrs': lrs,
            'training_args': vars(args),
            'compatibility': compatibility,
            }, ckpt_path)
    print(f"---saved {outdir}/{tag} ckpt!---")




def prepare_data(args):

    train_subs = np.arange(1, 9)
    train_nsd_subs = np.arange(1, 9)
    train_nsd_subs = train_nsd_subs[train_nsd_subs != args.subj]

    val_subs = [args.subj]


    train_dataset = NSD_ImageDataset(root_dir_nsd=args.data_dir, subjs=train_subs, subjs_nsd=train_nsd_subs, image_norm=True, phase='train')
    val_dataset = NSD_ImageDataset(root_dir_nsd=args.data_dir, subjs=val_subs, image_norm=True, phase='val', val_data_fraction=1)
    train_dl = torch.utils.data.DataLoader(train_dataset, num_workers=4, batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_dl = torch.utils.data.DataLoader(val_dataset, num_workers=4, batch_size=20, shuffle=False)


    return train_dl, test_dl



def validate_stage1_metadata(compatibility, data_dir, *, allow_untagged=False,
                             allow_data_relocation=False):
    """Check Stage1 provenance before loading it for Stage2 training.

    Relocation is an explicit assertion that the same preprocessed dataset has
    moved. It does not establish dataset identity or bypass model compatibility.
    """
    if compatibility.get('stage1_condition_supervision') != 'mixco_nce_v1' and not allow_untagged:
        raise RuntimeError(
            'Stage2 requires a Stage1 checkpoint trained with condition supervision. '
            'Use --allow_untagged_stage1 only for a verified compatible legacy checkpoint.'
        )
    checkpoint_data_dir = compatibility.get('data_dir')
    current_data_dir = os.path.abspath(data_dir)
    if checkpoint_data_dir and checkpoint_data_dir != current_data_dir:
        detail = (
            f'Stage1 checkpoint data_dir={checkpoint_data_dir} does not match '
            f'current data_dir={current_data_dir}'
        )
        if not allow_data_relocation:
            raise RuntimeError(
                detail + '. If the same preprocessed dataset has moved, verify its '
                'identity and pass --allow_data_relocation.'
            )
        warnings.warn(
            detail + '. Continuing because --allow_data_relocation was set; '
            'the caller is responsible for verifying dataset identity.',
            RuntimeWarning,
            stacklevel=2,
        )


def prepare_models(args):
    clip_img_embedder = FrozenOpenCLIPImageEmbedder(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        output_tokens=True,
        only_tokens=True,
        cache_dir=args.cache_dir
    )
    clip_img_embedder.to(device)

    clip_txt_embedder = None
    clip_seq_dim = 256
    clip_emb_dim = 1664
    clip_txt_emb_dim = 1280

    model = ZEBRA()




    autoenc, cnx = None, None
    if not args.pretrain:

        model.backbone = fMRIBackbone(
            dim=1024,
            vision_dim=clip_emb_dim,
            clip_txt_emb_dim=clip_txt_emb_dim,
            emb_dropout=0.25,
            pretrain=False
        )

        model.clipproj = CLIPProj()

        stage1_path = f"{args.exp_dir}/checkpoints/{args.stage1_ckpt}.pth"
        print(f"\033[91m >>> Loading ZEBRA Backbone weights from {stage1_path} >>> \033[0m")
        checkpoint = torch.load(stage1_path, map_location='cpu')
        compatibility = checkpoint.get('compatibility', {})
        validate_stage1_metadata(
            compatibility, args.data_dir,
            allow_untagged=args.allow_untagged_stage1,
            allow_data_relocation=args.allow_data_relocation,
        )
        missing, unexpected = model.load_state_dict(
            checkpoint['model_state_dict'], strict=False,
        )
        allowed_missing = {
            key for key in missing
            if key.startswith('diffusion_prior.')
            or key.startswith('blurry_recon_decoder.')
        }
        unexpected = list(unexpected)
        if set(missing) != allowed_missing or unexpected:
            raise RuntimeError(
                f'Unexpected Stage1 checkpoint structure: missing={missing}, unexpected={unexpected}'
            )
        del checkpoint
        print(f"\033[92m <<< Loaded Stage1 backbone from {stage1_path} <<< \033[0m")

        model.blurry_recon_decoder = BlurryReconDecoder()



        out_dim = clip_emb_dim
        depth = 6
        dim_head = 52
        heads = clip_emb_dim // 52
        timesteps = 100

        prior_network = PriorNetwork(
                dim=out_dim,
                depth=depth,
                dim_head=dim_head,
                heads=heads,
                causal=False,
                num_tokens = clip_seq_dim,
                learned_query_mode="pos_emb",
            )

        model.diffusion_prior = BrainDiffusionPrior(
            net=prior_network,
            image_embed_dim=out_dim,
            condition_on_text_encodings=False,
            timesteps=timesteps,
            cond_drop_prob=0.2,
            image_embed_scale=None,
        )

        autoenc = AutoencoderKL(
            down_block_types=['DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D', 'DownEncoderBlock2D'],
            up_block_types=['UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D', 'UpDecoderBlock2D'],
            block_out_channels=[128, 256, 512, 512],
            layers_per_block=2,
            sample_size=256,
        )
        ckpt = torch.load(os.path.join(args.cache_dir, 'sd_image_var_autoenc.pth'))
        autoenc.load_state_dict(ckpt)

        autoenc.eval()
        autoenc.requires_grad_(False)
        autoenc.to(device)

        from autoencoder.convnext import ConvnextXL
        cnx = ConvnextXL(os.path.join(args.cache_dir, 'convnext_xlarge_alpha0.75_fullckpt.pth'))
        cnx.requires_grad_(False)
        cnx.eval()
        cnx.to(device)

        model.blurry_recon_decoder = BlurryReconDecoder()

    else:

        model.backbone = fMRIBackbone(
            dim=1024,
            vision_dim=clip_emb_dim,
            clip_txt_emb_dim=clip_txt_emb_dim,
            emb_dropout=0.1,
            pretrain=True
        )

        model.clipproj = CLIPProj()
        checkpoint = torch.load(f'{args.cache_dir}/coco_tokens_avg_proj.pth')
        model.clipproj.load_state_dict(checkpoint)


    utils.count_params(model)

    clip_txt_embedder = FrozenOpenCLIPEmbedder2(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        layer="last",
        legacy=False,
        always_return_pooled=True,
        cache_dir=args.cache_dir

    )
    clip_txt_embedder.to(device)



    if args.pretrain:
        for param in model.parameters():
            param.requires_grad_(True)
    else:
        for param in model.parameters():
            param.requires_grad_(True)
        for param in model.clipproj.parameters():
            param.requires_grad_(True)

        frozen_modules = [
            model.backbone.fmri_encoder,
            model.backbone.invariant_feature_blocks,
            model.backbone.norm_i,
            model.backbone.subj_classifier,
            model.backbone.subj_discriminator,
            model.backbone.decoder
        ]
        for module in frozen_modules:
            for param in module.parameters():
                param.requires_grad_(False)

    return model, clip_img_embedder, clip_txt_embedder, autoenc, cnx


def trainable_modules_check(is_main_process, model):
    if is_main_process:
        print("\033[92m================================== \033[0m")
        print("\033[92m Checking ... \033[0m")
        print("\033[92m================================== \033[0m")
        for name, param in model.named_parameters():
            if param.requires_grad == False:
                print(f"\033[94m Frozen: {name} \033[0m")
            else:
                print(f"\033[91m Trainable: {name} \033[0m")



def train(args):

    train_dl, test_dl = prepare_data(args)
    model, clip_img_embedder, clip_txt_embedder, autoenc, cnx = prepare_models(args)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.max_lr)

    num_iterations_per_epoch = len(train_dl)

    print("batch_size =", args.batch_size, "num_iterations_per_epoch =", num_iterations_per_epoch)

    if args.lr_scheduler_type == 'linear':
        lr_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            total_iters=int(np.floor(args.num_epochs*num_iterations_per_epoch)),
            last_epoch=-1
        )
    elif args.lr_scheduler_type == 'cycle':
        total_steps=int(np.floor(args.num_epochs*num_iterations_per_epoch))
        print("total_steps", total_steps)
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.max_lr,
            total_steps=total_steps,
            final_div_factor=1,
            div_factor=10,
            last_epoch=-1, pct_start=0.1
        )
    else:
        total_steps = int(np.floor(args.num_epochs * num_iterations_per_epoch))
        print("total_steps", total_steps)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=2, T_mult=2
        )

    epoch = 0
    losses, test_losses, lrs = [], [], []
    best_metric = 0
    torch.cuda.empty_cache()
    model, optimizer, train_dl, lr_scheduler = accelerator.prepare(model, optimizer, train_dl, lr_scheduler)
    loss_cls = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    global_step = 0


    trainable_modules_check(accelerator.is_main_process, accelerator.unwrap_model(model))


    if args.resume_from_ckpt is not None:
        checkpoint = torch.load(args.resume_from_ckpt, map_location='cpu')
        accelerator.unwrap_model(model).load_state_dict(
            checkpoint['model_state_dict'], strict=True,
        )
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        epoch = checkpoint['epoch'] + 1
        global_step = epoch * len(train_dl)
        print(f"\033[92m ************ Load from checkpoint at epoch {epoch} \033[0m")
        del checkpoint



    for epoch in tqdm(range(epoch, args.num_epochs), disable=(local_rank!=0)):
        model.train()

        for idx, batch in enumerate(tqdm(train_dl, disable=(local_rank!=0))):

            with torch.cuda.amp.autocast(dtype=data_type):
                optimizer.zero_grad()
                context = (
                    f'stage={1 if args.pretrain else 2} epoch={epoch} '
                    f'batch={idx} rank={accelerator.process_index}'
                )

                fMRIs = batch["fMRIs"] # [B, 1, 256, 256]
                subj_lbl = batch["subj_lbl"]
                image = batch["gt_image"]
                text = batch["txt"]
                cls_labels = batch["multi_cls_labels"]

                fMRIs = fMRIs.to(device)
                subj_lbl = subj_lbl.to(device).long()
                image = image.to(device).float()
                cls_labels = cls_labels.to(device)

                diagnostic_metadata = {
                    key: batch[key]
                    for key in ('dataset_index', 'image_idx', 'fmri_idx', 'subject_idx')
                    if key in batch
                }
                utils.check_finite_tensors({'fmri_input': fMRIs}, context=f'{context} input')

                clip_vision_target = clip_img_embedder(image)
                utils.check_finite_tensors(
                    {'clip_vision_target': clip_vision_target},
                    context=f'{context} target',
                )

                if args.pretrain:
                    fMRIs, perm, betas, select = utils.mixco(fMRIs)
                    utils.check_finite_tensors({'fmri_after_mixco': fMRIs}, context=f'{context} mixco')

                    out = model(
                        fMRIs,
                        mode='pretrain',
                        grl_lambda=1.0,
                    )
                    fmri_recon = out['fmri_recon']
                    clip_embed_all = out['clip_embed_all']
                    clip_embed_i = out['clip_embed_i']
                    pred_subj_cls = out['pred_subj_cls']
                    pred_subj_dis = out['pred_subj_dis']
                    retained_gradients = utils.retain_gradients({
                        'fmri_recon': fmri_recon,
                        'clip_embed_all': clip_embed_all,
                        'clip_embed_i': clip_embed_i,
                        'brain_embed': out['brain_embed'],
                        'brain_embed_i': out['brain_embed_i'],
                        'brain_embed_s': out['brain_embed_s'],
                        'pred_subj_cls': pred_subj_cls,
                        'pred_subj_dis': pred_subj_dis,
                    })




                    # Reconstruction and embedding alignment
                    loss_recon = F.mse_loss(
                        rearrange(fmri_recon, 'b c h w -> b (c h w)'),
                        rearrange(fMRIs, 'b c h w -> b (c h w)')
                    )

                    clip_vision_target_norm = nn.functional.normalize(clip_vision_target.flatten(1), dim=-1)

                    clip_vision_embeds_norm = nn.functional.normalize(clip_embed_all.flatten(1), dim=-1)  # [B, C * H * W]
                    loss_clip_vision = utils.mixco_nce(
                        clip_vision_embeds_norm,
                        clip_vision_target_norm,
                        temp=.006,
                        perm=perm, betas=betas, select=select
                    )

                    clip_vision_embeds_norm_i = nn.functional.normalize(
                        clip_embed_i.flatten(1), dim=-1,
                    )
                    loss_clip_vision_i = utils.mixco_nce(
                        clip_vision_embeds_norm_i,
                        clip_vision_target_norm,
                        temp=.006,
                        perm=perm, betas=betas, select=select,
                    )


                    # Subject classification and adversarial invariance
                    loss_subj_cls = F.cross_entropy(
                        pred_subj_cls,
                        subj_lbl.long()
                    )
                    loss_subj_dis = F.cross_entropy(
                        pred_subj_dis,
                        subj_lbl.long()
                    )
                    loss = loss_recon \
                           + loss_clip_vision \
                           + args.invariant_clip_scale * loss_clip_vision_i \
                           + loss_subj_cls + loss_subj_dis
                    loss_components = {
                        'loss_recon': loss_recon,
                        'loss_clip_vision': loss_clip_vision,
                        'loss_clip_vision_i': loss_clip_vision_i,
                        'loss_subj_cls': loss_subj_cls,
                        'loss_subj_dis': loss_subj_dis,
                    }

                else:
                    out = model(
                        fMRIs,
                        mode='prior',
                        clip_vision_target=clip_vision_target,
                    )
                    clip_embed = out['clip_embed']
                    clip_embed_s = out['clip_embed_s']
                    pred_image_cls = out['pred_image_cls']
                    pred_image_dis = out['pred_image_dis']
                    pred_image_cls_all = out['pred_image_cls_all']
                    loss_prior = out['loss_prior']
                    prior_out = out['prior_out']
                    clip_text_embeds = out['clip_text_embeds']
                    image_enc_pred = out['image_enc_pred']
                    retained_gradients = utils.retain_gradients({
                        'clip_embed': clip_embed,
                        'clip_embed_s': clip_embed_s,
                        'prior_out': prior_out,
                        'image_enc_pred': image_enc_pred,
                    })

                    # Vision embedding alignment
                    clip_vision_target_norm = nn.functional.normalize(clip_vision_target.flatten(1), dim=-1)

                    clip_vision_embeds_norm = nn.functional.normalize(clip_embed.flatten(1), dim=-1)  # [B, C * H * W]
                    loss_clip_vision = utils.mixco_nce(
                        clip_vision_embeds_norm,
                        clip_vision_target_norm)


                    clip_vision_embeds_norm_s = nn.functional.normalize(clip_embed_s.flatten(1), dim=-1)  # [B, C * H * W]
                    loss_clip_vision_s = utils.mixco_nce(
                        clip_vision_embeds_norm_s,
                        clip_vision_target_norm)


                    # Image classification and adversarial residual loss
                    loss_image_cls_all = loss_cls(
                        pred_image_cls_all,
                        cls_labels.float()
                    )

                    loss_image_cls = loss_cls(
                        pred_image_cls,
                        cls_labels.float()
                    )

                    loss_image_dis = loss_cls(
                        pred_image_dis,
                        cls_labels.float()
                    )

                    # Text embedding alignment
                    _, clip_text_target = clip_txt_embedder(text)
                    clip_text_target_norm = nn.functional.normalize(clip_text_target.flatten(1), dim=-1)
                    clip_text_embeds_norm = F.normalize(clip_text_embeds.flatten(1), dim=-1)  # [B * S, C]
                    loss_clip_txt = utils.mixco_nce(clip_text_embeds_norm, clip_text_target_norm)



                    # Auxiliary low-level reconstruction
                    image_enc = autoenc.encode(2 * image - 1).latent_dist.mode() * 0.18215
                    loss_blurry = l1(image_enc_pred, image_enc)


                    loss = loss_prior * 30 + loss_clip_vision * 0.5 + loss_clip_vision_s + loss_image_cls_all * 0.5 + loss_image_cls + loss_image_dis + loss_clip_txt * 0.25 + loss_blurry * 0.5
                    loss_components = {
                        'loss_prior': loss_prior,
                        'loss_clip_vision': loss_clip_vision,
                        'loss_clip_vision_s': loss_clip_vision_s,
                        'loss_image_cls_all': loss_image_cls_all,
                        'loss_image_cls': loss_image_cls,
                        'loss_image_dis': loss_image_dis,
                        'loss_clip_txt': loss_clip_txt,
                        'loss_blurry': loss_blurry,
                    }



                utils.check_loss(loss, components=loss_components, context=context, model=model)
                accelerator.backward(loss)
                accelerator.unscale_gradients(optimizer)
                utils.clip_grad_norm_or_raise(
                    model.parameters(),
                    max_norm=1.0,
                    diagnostics={**diagnostic_metadata, **retained_gradients},
                )
                optimizer.step()

                losses.append(loss.item())
                lrs.append(optimizer.param_groups[0]['lr'])

                if args.lr_scheduler_type is not None:
                    lr_scheduler.step()
                global_step += 1

                if args.use_wandb and accelerator.is_main_process:
                    wandb.log({"lr": lr_scheduler.get_last_lr()[0]}, step=global_step)
                    wandb.log({"loss": loss.item()}, step=global_step)
                    if args.pretrain:
                        wandb.log({"loss_recon": loss_recon.item()}, step=global_step)
                        wandb.log({"loss_clip_vision": loss_clip_vision.item()}, step=global_step)
                        wandb.log({"loss_clip_vision_i": loss_clip_vision_i.item()}, step=global_step)
                        wandb.log({"grl_lambda": 1.0}, step=global_step)
                        wandb.log({"loss_subj_cls": loss_subj_cls.item()}, step=global_step)
                        wandb.log({"loss_subj_dis": loss_subj_dis.item()}, step=global_step)
                    else:
                        wandb.log({"loss_prior": loss_prior.item()}, step=global_step)
                        wandb.log({"loss_clip_vision": loss_clip_vision.item()}, step=global_step)
                        wandb.log({"loss_clip_vision_s": loss_clip_vision_s.item()}, step=global_step)
                        wandb.log({"loss_clip_txt": loss_clip_txt.item()}, step=global_step)
                        wandb.log({"loss_image_cls": loss_image_cls.item()}, step=global_step)
                        wandb.log({"loss_image_dis": loss_image_dis.item()}, step=global_step)
                        wandb.log({"loss_blurry": loss_blurry.item()}, step=global_step)





        # Validation
        model.eval()

        test_fwd_percent_correct = []
        test_bwd_percent_correct = []
        text_fwd_percent_correct = []
        condition_fwd_percent_correct = []
        condition_bwd_percent_correct = []
        condition_text_fwd_percent_correct = []
        test_blurry_pixcorr = []

        if accelerator.is_main_process:
            eval_model = accelerator.unwrap_model(model)
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=data_type):
                for test_i, batch in enumerate(test_dl):

                    fMRIs = batch["fMRIs"]  # [B, 1, 1, 256, 256]
                    text = batch["txt"]
                    image = batch["gt_image"]
                    fMRIs = fMRIs.to(device)
                    image = image.to(device)
                    cls_labels = batch["multi_cls_labels"]
                    cls_labels = cls_labels.to(device)

                    fMRI = fMRIs[:, :, 0]

                    clip_vision_target = clip_img_embedder(image.float())
                    _, clip_text_target = clip_txt_embedder(text)


                    if args.pretrain:
                        clip_vision_embeds, condition_vision_embeds = eval_model.backbone(
                            fMRI,
                            pretrain=True,
                            infer=True,
                            return_condition=True,
                        )
                        clip_text_embeds = eval_model.clipproj(clip_vision_embeds)
                        condition_text_embeds = eval_model.clipproj(condition_vision_embeds)
                        clip_text_norm = nn.functional.normalize(clip_text_embeds.flatten(1), dim=-1)
                        clip_vision_norm = nn.functional.normalize(clip_vision_embeds.flatten(1), dim=-1)
                        condition_text_norm = nn.functional.normalize(condition_text_embeds.flatten(1), dim=-1)
                        condition_vision_norm = nn.functional.normalize(condition_vision_embeds.flatten(1), dim=-1)


                    else:
                        clip_vision_embeds = eval_model.backbone(fMRI, infer=True)

                        _, prior_out = eval_model.diffusion_prior(
                            text_embed=clip_vision_embeds,
                            image_embed=clip_vision_target,
                        )
                        clip_text_embeds = eval_model.clipproj(prior_out)
                        clip_text_norm = nn.functional.normalize(clip_text_embeds.flatten(1), dim=-1)
                        clip_vision_norm = nn.functional.normalize(prior_out.flatten(1), dim=-1)

                        random_samps = np.random.choice(np.arange(len(image)), size=len(image) // 4 + 1, replace=False)
                        image_enc_pred, _ = eval_model.blurry_recon_decoder(prior_out[random_samps])
                        blurry_recon_images = (
                                autoenc.decode(image_enc_pred / 0.18215).sample / 2 + 0.5).clamp(0, 1)
                        pixcorr = utils.pixcorr(image[random_samps], blurry_recon_images)
                        test_blurry_pixcorr.append(pixcorr.item())

                    clip_vision_target_norm = nn.functional.normalize(clip_vision_target.flatten(1), dim=-1)
                    clip_text_target_norm = nn.functional.normalize(clip_text_target.flatten(1), dim=-1)


                    labels = torch.arange(len(clip_text_norm)).to(clip_text_norm.device)
                    text_fwd_percent_correct.append(
                        utils.topk(utils.batchwise_cosine_similarity(clip_text_norm, clip_text_target_norm), labels,
                                   k=5).item())


                    labels = torch.arange(len(clip_vision_norm)).to(clip_vision_norm.device)
                    test_fwd_percent_correct.append(utils.topk(
                        utils.batchwise_cosine_similarity(clip_vision_norm, clip_vision_target_norm), labels, k=1).item())
                    test_bwd_percent_correct.append(utils.topk(
                        utils.batchwise_cosine_similarity(clip_vision_target_norm, clip_vision_norm), labels, k=1).item())
                    if args.pretrain:
                        condition_fwd_percent_correct.append(utils.topk(
                            utils.batchwise_cosine_similarity(condition_vision_norm, clip_vision_target_norm),
                            labels, k=1,
                        ).item())
                        condition_bwd_percent_correct.append(utils.topk(
                            utils.batchwise_cosine_similarity(clip_vision_target_norm, condition_vision_norm),
                            labels, k=1,
                        ).item())
                        condition_text_fwd_percent_correct.append(utils.topk(
                            utils.batchwise_cosine_similarity(condition_text_norm, clip_text_target_norm),
                            labels, k=5,
                        ).item())


                print(f'\033[92m Evaluating Epoch {epoch} ... \033[0m')
                print(f'\033[92m \ttest_fwd_percent_correct: {np.mean(test_fwd_percent_correct)} \033[0m')
                print(f'\033[92m \ttest_bwd_percent_correct: {np.mean(test_bwd_percent_correct)} \033[0m')
                print(f'\033[92m \ttext_fwd_percent_correct: {np.mean(text_fwd_percent_correct)} \033[0m')
                if args.pretrain:
                    print(f'\033[96m \tcondition_fwd_percent_correct: {np.mean(condition_fwd_percent_correct)} \033[0m')
                    print(f'\033[96m \tcondition_bwd_percent_correct: {np.mean(condition_bwd_percent_correct)} \033[0m')
                    print(f'\033[96m \tcondition_text_fwd_percent_correct: {np.mean(condition_text_fwd_percent_correct)} \033[0m')
                if not args.pretrain:
                    print(f'\033[92m \ttest_blurry_pixcorr     : {np.mean(test_blurry_pixcorr)} \033[0m')

                if args.use_wandb:
                    wandb.log({"test_fwd_percent_correct": np.mean(test_fwd_percent_correct)}, step=global_step)
                    wandb.log({"test_bwd_percent_correct": np.mean(test_bwd_percent_correct)}, step=global_step)
                    wandb.log({"text_fwd_percent_correct": np.mean(text_fwd_percent_correct)}, step=global_step)
                    if args.pretrain:
                        wandb.log({
                            "condition_fwd_percent_correct": np.mean(condition_fwd_percent_correct),
                            "condition_bwd_percent_correct": np.mean(condition_bwd_percent_correct),
                            "condition_text_fwd_percent_correct": np.mean(condition_text_fwd_percent_correct),
                        }, step=global_step)
                    if not args.pretrain:
                        wandb.log({"test_blurry_pixcorr": np.mean(test_blurry_pixcorr)}, step=global_step)

            if args.pretrain:
                metric = (
                    np.mean(condition_fwd_percent_correct)
                    + np.mean(condition_bwd_percent_correct)
                    + np.mean(condition_text_fwd_percent_correct)
                )
            else:
                metric = (
                    np.mean(test_fwd_percent_correct)
                    + np.mean(test_bwd_percent_correct)
                    + np.mean(text_fwd_percent_correct)
                )

            if not np.isfinite(metric):
                raise FloatingPointError(f'Non-finite checkpoint metric at epoch {epoch}: {metric}')

            if metric > best_metric:
                best_metric = metric
                best_epoch = epoch
                print(f"\033[92m New best test metric: {best_metric} \033[0m")
                if args.pretrain:
                    save_ckpt('brain_model', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)
                else:
                    save_ckpt('brain_model_prior', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)

            else:
                print(f"\033[91m Current metric: {metric}, best metric loss is {best_metric} in Epoch {best_epoch} \033[0m")

        accelerator.wait_for_everyone()
        torch.cuda.empty_cache()
        gc.collect()

    if args.ckpt_saving:
        if args.pretrain:
            save_ckpt('brain_model_last', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)
        else:
            save_ckpt('brain_model_prior_last', epoch, model, optimizer, lr_scheduler, losses, test_losses, lrs)
    print("\n===Finished!===\n")


if __name__ == "__main__":
    local_rank = os.getenv('RANK')
    if local_rank is None:
        local_rank = 0
    else:
        local_rank = int(local_rank)
    print("LOCAL RANK ", local_rank)

    data_type = torch.bfloat16
    num_devices = torch.cuda.device_count()
    if num_devices == 0: num_devices = 1

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        split_batches=False,
        mixed_precision="bf16",
        kwargs_handlers=[ddp_kwargs],
    )

    print("PID of this process =", os.getpid())
    device = accelerator.device
    print("device:", device)
    world_size = accelerator.state.num_processes
    distributed = not accelerator.state.distributed_type == 'NO'
    num_devices = torch.cuda.device_count()
    if num_devices == 0 or not distributed: num_devices = 1
    num_workers = num_devices
    print(accelerator.state)

    print("distributed =", distributed, "num_devices =", num_devices, "local rank =", local_rank, "world size =",
          world_size, "data_type =", data_type)
    print = accelerator.print

    parser = argparse.ArgumentParser(description="Model Training Configuration")
    parser.add_argument(
        "--subj", type=int, default=1, choices=[1, 2, 5, 7],
        help="Validate on which subject?",
    )
    parser.add_argument(
        "--batch_size", type=int, default=10,
        help="Batch size can be increased by 10x if only training retreival submodule and not diffusion prior",
    )
    parser.add_argument(
        "--num_epochs", type=int, default=150,
        help="number of epochs of training",
    )
    parser.add_argument(
        "--lr_scheduler_type", type=str, default='cycle', choices=['cycle', 'linear', 'cosine'],
    )
    parser.add_argument(
        "--exp_dir", type=str, default='./saved_weights_ours',
    )
    parser.add_argument(
        "--ckpt_saving", action=argparse.BooleanOptionalAction, default=True,
    )
    parser.add_argument(
        "--cache_dir", type=str, default='./pretrained_weights/',
    )
    parser.add_argument(
        "--data_dir", type=str, default='./NSD_fsLR',
        help="NSD preprocessing root",
    )
    parser.add_argument(
        "--allow_untagged_stage1", action=argparse.BooleanOptionalAction, default=False,
        help="allow a legacy Stage1 checkpoint without condition-supervision metadata",
    )
    parser.add_argument(
        "--allow_data_relocation", action=argparse.BooleanOptionalAction, default=False,
        help="allow Stage1 data at a new path after verifying it is the same preprocessed dataset",
    )
    parser.add_argument(
        "--stage1_ckpt", type=str, default="brain_model",
        choices=["brain_model", "brain_model_last"],
        help="Stage1 checkpoint tag loaded by Stage2",
    )
    parser.add_argument(
        "--invariant_clip_scale", type=float, default=0.5,
        help="Stage1 condition-branch semantic alignment weight",
    )

    parser.add_argument(
        "--pretrain", action=argparse.BooleanOptionalAction, default=False,
        help="train the Stage1 backbone; omit this flag for Stage2 diffusion-prior training",
    )
    parser.add_argument(
        "--resume_from_ckpt", type=str, default=None,
    )
    parser.add_argument(
        "--seed", type=int, default=42,
    )
    parser.add_argument(
        "--max_lr", type=float, default=3e-4,
    )
    parser.add_argument(
        "--use_wandb", action=argparse.BooleanOptionalAction, default=False,
        help="enable Weights & Biases logging",
    )
    args = parser.parse_args()
    utils.seed_everything(args.seed)

    os.makedirs(f'{args.exp_dir}/checkpoints/', exist_ok=True)
    outdir = os.path.abspath(f'{args.exp_dir}/checkpoints')

    if args.use_wandb and accelerator.is_main_process:
        wandb.login()
        if args.pretrain:
            wandb.init(project="ZEBRA", name=f"pretrain--exp_{args.exp_dir.split('exp_')[-1]}", config=vars(args))
        else:
            wandb.init(project="ZEBRA", name=f"prior--exp_{args.exp_dir.split('exp_')[-1]}", config=vars(args))

    train(args)
