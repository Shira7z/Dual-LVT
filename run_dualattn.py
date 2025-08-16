import os
import sys

import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DataParallel
from torch.optim import Adam
from tqdm import tqdm
import matplotlib.pyplot as plt
import csv
from monai.losses import DiceFocalLoss, TverskyLoss
from monai.metrics import DiceMetric, MeanIoU, HausdorffDistanceMetric
import argparse

from network.dualattnnet3d import DualAttnUNet as DualAttnUNet3D
from network.dualattnnet2d import DualAttnUNet as DualAttnUNet2D
from data.dataset import Radcure, MosMed, QaTaCOV19
from data.utils import Transform2D, Transform3D
from utils import set_random_seeds, get_logger, load_checkpoint, handle_exception

SEED = 42 
RUN_NAME = f'dualattn-{sys.argv[1]}'
DATA_DIR = "<directory path to your dataset>"
SAVE_DIR = '<your save directory>'
# experiment configuration
CONFIG = {'radcure': {'batch_size': 16, 'crop_size': 128},
          'mosmed': {'batch_size': 64, 'crop_size': 512},
          'qatacov19': {'batch_size': 16, 'crop_size': 256},
          'lr': 1e-3,
          'weight_decay': 1e-3,
          'num_epoch': 200,},

os.makedirs(SAVE_DIR, exist_ok=True)

sys.excepthook = handle_exception()

logger = get_logger()

class SegmentLoss(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.dice_focal_loss = DiceFocalLoss(include_background=True,
                                             to_onehot_y=False,
                                             sigmoid=True,
                                             softmax=False)
        self.tversky_loss = TverskyLoss(include_background=True,
                                        to_onehot_y=False,
                                        sigmoid=True,
                                        alpha=0.5,
                                        beta=0.5)

    def forward(self, y_pred: torch.FloatTensor, y_true: torch.LongTensor) -> torch.FloatTensor:
        # Losses
        l_dfc = self.dice_focal_loss(y_pred, y_true)
        l_tvr = self.tversky_loss(y_pred, y_true)
        return l_dfc + l_tvr

# Main Function
def main(args):

    logger.info("GPU set-up")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    logger.info("Setting random seeds")
    set_random_seeds(SEED)

    # recording and checkpoint
    csv_path = os.path.join(SAVE_DIR, f'metrics_{RUN_NAME}.csv')
    if not os.path.exists(csv_path):
        with open(csv_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Epoch", "Train Loss", "Valid Loss", 
                             "Train Dice Score", "Train IoU Score", "Train HD95 Score", 
                             "Valid Dice Score", "Valid IoU Score", "Valid HD95 Score", 
                             "Test Dice Score", "Test IoU Score", "Test HD95 Score"])
        logger.info(f"Created new CSV file: {csv_path}")
    else:
        logger.info(f"CSV file already exists, appending to: {csv_path}")
        
    checkpoint_dir = os.path.join(SAVE_DIR, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    output_dir_train = os.path.join(SAVE_DIR, 'output_imgs', 'train')
    output_dir_test = os.path.join(SAVE_DIR, 'output_imgs', 'test')
    os.makedirs(output_dir_train, exist_ok=True)
    os.makedirs(output_dir_test, exist_ok=True)

    # Dataset and DataLoader Setup
    logger.info("building dataset")
    if args.dataset == 'radcure':
        trainset = Radcure(data_dir=os.path.join(DATA_DIR, 'train'),
                           transform=Transform3D(),
                           crop_size=128)
        validset = Radcure(data_dir=os.path.join(DATA_DIR, 'valid'),
                           transform=Transform3D(split='valid'),
                           crop_size=128)
        testset = Radcure(data_dir=os.path.join(DATA_DIR, 'test'),
                          transform=Transform3D(split='test'),
                          crop_size=128)
        
        image_size = (64, 128, 128)
        
    elif args.dataset == 'mosmed':
        trainset = MosMed(data_dir=os.path.join(DATA_DIR, 'train'),
                          transform=Transform2D(crop_size=512, split='train'))
        validset = MosMed(data_dir=os.path.join(DATA_DIR, 'valid'),
                          transform=Transform3D(crop_size=512, split='valid'))
        testset = MosMed(data_dir=os.path.join(DATA_DIR, 'test'),
                         transform=Transform3D(crop_size=512, split='test'))
        
        image_size = (512, 512)
        
    elif args.dataset == 'qatacov19':
        trainset = QaTaCOV19(data_dir=os.path.join(DATA_DIR, 'train'),
                             transform=Transform2D(crop_size=256, split='train'))
        validset = QaTaCOV19(data_dir=os.path.join(DATA_DIR, 'valid'),
                             transform=Transform2D(crop_size=256, split='valid'))
        testset = QaTaCOV19(data_dir=os.path.join(DATA_DIR, 'test'),
                            transform=Transform3D(crop_size=256, split='test'))
        
        image_size = (256, 256)
    
    train_loader = DataLoader(trainset,
                              batch_size=CONFIG[args.batch_size]['batch_size'],
                              shuffle=True,
                              num_workers=16,
                              pin_memory=True)
    valid_loader = DataLoader(validset,
                              batch_size=CONFIG[args.batch_size]['batch_size'],
                              shuffle=False,
                              num_workers=16,
                              pin_memory=True)
    test_loader = DataLoader(testset,
                             batch_size=CONFIG[args.batch_size]['batch_size'],
                             shuffle=False,
                             num_workers=16,
                             pin_memory=True)
    logger.info("dataset built")

    logger.info("initializing model")
    if args.dataset == 'radcure':
        model = DualAttnUNet3D(img_in_chans=1,
                               lang_in_chans=768, # MedBert embedding dim
                               out_channels=1,
                               seq_length=83,
                               img_size=(64, 128, 128),
                               window_size=(7, 7, 7),
                               patch_size=(2, 2, 2),
                               depths=(2, 2, 2, 2),
                               num_heads=(4, 4, 2, 1),
                               feature_size=48,
                               norm_name="instance",
                               drop_rate=0.0,
                               attn_drop_rate=0.0,
                               dropout_path_rate=0.0,
                               normalize=True,
                               use_gateclip=True,
                               use_checkpoint=False,
                               spatial_dims=3)
    elif args.dataset in ['mosmed', 'qatacov19']:
        model = DualAttnUNet2D(img_in_chans=1,
                               lang_in_chans=768, # MedBert embedding dim
                               out_channels=1,
                               seq_length=83,
                               img_size=image_size,
                               window_size=(7, 7),
                               patch_size=(2, 2),
                               depths=(2, 2, 2, 2),
                               num_heads=(4, 4, 2, 1),
                               feature_size=48,
                               norm_name="instance",
                               drop_rate=0.0,
                               attn_drop_rate=0.0,
                               dropout_path_rate=0.0,
                               normalize=True,
                               use_gateclip=True,
                               use_checkpoint=False,
                               spatial_dims=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model = DataParallel(model)
    
    # HUClip: put u and l in another optimization group with different learning rate
    gate_clip_params = [model.module.gate_clip.softclamp.upper_bound, model.module.gate_clip.softclamp.lower_bound]
    model_params = [param for k, param in model.module.named_parameters() if k not in ['gate_clip.softclamp.upper_bound', 'gate_clip.softclamp.lower_bound']]
    optimizer = Adam([{'params': gate_clip_params, 'lr': 0.1, 'weight_decay': 0},
                      {'params': model_params, 'lr': CONFIG['lr'], 'weight_decay': CONFIG['weight_decay']}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['num_epoch'], eta_min=1e-6)

    # loss 
    composite_loss = SegmentLoss()
    mse_loss = torch.nn.MSELoss()

    # eval metrics
    dice_metric = DiceMetric(include_background=True,
                             reduction="mean",
                             get_not_nans=True)
    iou_metric = MeanIoU(include_background=True,
                         reduction="mean",
                         get_not_nans=True)
    hd95_metric = HausdorffDistanceMetric(include_background=True,
                                          percentile=95,
                                          reduction="mean",
                                          get_not_nans=True)

    # resume if ckpt otherwise starting from epoch 0
    start_epoch = load_checkpoint(checkpoint_dir, model, optimizer, device)
    
    for epoch in range(start_epoch, CONFIG['num_epoch']):
        
        model.train()
        train_epoch_loss = 0
        for batch_data in tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{CONFIG['num_epoch']}", miniters=1, ncols=80, leave=True):
            inputs, labels, embeddings = batch_data["image"].to(device), batch_data["label"].to(device), batch_data["embedding"].to(device)
            labels = labels.unsqueeze(1)
            embeddings = embeddings.permute(0, 2, 1)

            optimizer.zero_grad()
            outputs = model(inputs, embeddings)
            # segmentatoin loss
            loss = composite_loss(outputs, labels)
            # update group clipping boundary
            u, l = model.module.gate_clip.softclamp.get_clip_range()
            loss += 0.01*mse_loss(l, u).add(1e-6).log()

            loss.backward()
            optimizer.step()

            train_epoch_loss += loss.item()
            outputs_binary = (torch.sigmoid(outputs) > 0.5).float()
            dice_metric(y_pred=outputs_binary, y=labels)
            iou_metric(y_pred=outputs_binary, y=labels)
            hd95_metric(y_pred=outputs_binary, y=labels)

        avg_train_loss = train_epoch_loss / len(train_loader)
        avg_train_dice_score = dice_metric.aggregate()[0].item()
        avg_train_iou_score = dice_metric.aggreagate()[0].item()
        avg_train_hd95_score = hd95_metric.aggregate()[0].item()
        logger.info(f"Epoch {epoch + 1}/{CONFIG['num_epoch']}, Training Loss: {avg_train_loss:.6f} "+\
                    f"Dice Score: {avg_train_dice_score:.6f} "+\
                    f"IoU Score: {avg_train_iou_score:.6f} "+\
                    f"HD95 Score: {avg_train_hd95_score:.6f}")
        # Reset metrics after aggregation
        dice_metric.reset()
        iou_metric.reset()
        hd95_metric.reset()

        scheduler.step()

        # Save training images
        slice_indices = [24, 28, 32, 36, 40] # selected slice from a volume for visual
        fig, axes = plt.subplots(3, len(slice_indices), figsize=(20, 10))
        for i, slice_index in enumerate(slice_indices):
            slice_input = inputs[0, 0, slice_index - 1].detach().cpu()
            slice_output = outputs_binary[0, 0, slice_index - 1].detach().cpu()
            slice_labels = labels[0, 0, slice_index - 1].detach().cpu()                    
            axes[0, i].imshow(slice_input.numpy(), cmap='gray')
            axes[0, i].set_title(f"Input - Slice {slice_index}")
            axes[0, i].axis('off')                    
            axes[1, i].imshow(slice_output.numpy(), cmap='gray')
            axes[1, i].set_title(f"Outputs - Slice {slice_index}")
            axes[1, i].axis('off')                    
            axes[2, i].imshow(slice_labels.numpy(), cmap='gray')
            axes[2, i].set_title(f"Labels - Slice {slice_index}")
            axes[2, i].axis('off')                    
        img_path = os.path.join(output_dir_train, f"epoch_{epoch+1}.png")
        plt.tight_layout()
        plt.savefig(img_path)
        plt.close(fig)

        logger.info(f"Epoch {epoch + 1}/{CONFIG['num_epoch']}: Training Loss: {avg_train_loss:.6f} "+\
                    f"Dice Score: {avg_train_dice_score:.4f} "+\
                    f"IoU Score: {avg_train_iou_score:.4f} "+\
                    f"HD95 Score: {avg_train_hd95_score:.4f}")
        
        # Validation Phase
        model.eval()
        with torch.no_grad():
            val_epoch_loss = 0
            for val_data in tqdm(valid_loader, desc=f"Validation Epoch {epoch + 1}/{CONFIG['num_epoch']}", miniters=1, ncols=80):
                val_inputs, val_labels, val_embeddings = val_data["image"].to(device), val_data["label"].to(device), val_data["embedding"].to(device)
                val_labels = val_labels.unsqueeze(1)
                val_embeddings = val_embeddings.permute(0, 2, 1)
                val_outputs = model(val_inputs, val_embeddings)

                val_loss = composite_loss(val_outputs, val_labels)
                val_epoch_loss += val_loss.item()

                val_outputs_binary = (torch.sigmoid(val_outputs) > 0.5).float()
                dice_metric(y_pred=val_outputs_binary, y=val_labels)
                iou_metric(y_pred=val_outputs_binary, y=val_labels)
                hd95_metric(y_pred=val_outputs_binary, y=val_labels)

            avg_val_loss = val_epoch_loss / len(valid_loader)
            avg_val_dice_score = dice_metric.aggregate()[0].item()
            avg_val_iou_score = iou_metric.aggregate()[0].item()
            avg_val_hd95_score = hd95_metric.aggregate()[0].item()
            dice_metric.reset()
            iou_metric.reset()
            hd95_metric.reset()

            print(f"Validation - Loss: {avg_val_loss:.6f}: Dice Score: {avg_val_dice_score:.4f} "+\
                  f"IoU Score: {avg_val_iou_score:.4f} "+\
                  f"HD95 Score: {avg_val_hd95_score:.4f}")
            
            # Save best model
            if avg_val_dice_score > best_val_dice_score:
                best_val_dice_score = avg_val_dice_score
                ckpt_dict = {'epoch': epoch + 1,
                             'model_state_dict': model.state_dict(),
                             'optimizer_state_dict': optimizer.state_dict(),
                             'scheduler_state_dict': scheduler.state_dict(),
                             'loss': avg_val_loss,}
                torch.save(ckpt_dict, os.path.join(checkpoint_dir, 'best_model.pth'))
                logger.info(f"Best valid metric model saved at epoch {epoch+1} with validation Dice score: {best_val_dice_score:.4f}")

            # save lastest checkpoints also
            ckpt_dict = {'epoch': epoch,
                         'model_state_dict': model.state_dict(),
                         'optimizer_state_dict': optimizer.state_dict(),
                         'scheduler_state_dict': scheduler.state_dict(),
                         'loss': train_epoch_loss / len(train_loader),}
            torch.save(ckpt_dict, os.path.join(checkpoint_dir, 'latest_checkpoint.pth'))

        # Final Test Phase
        with torch.no_grad():
            for test_data in tqdm(test_loader, desc=f"Test Epoch {epoch + 1}/{CONFIG['num_epoch']}", miniters=1, ncols=80):
                test_inputs, test_labels, test_embeddings = test_data["image"].to(device), test_data["label"].to(device), test_data["embedding"].to(device)
                test_labels = test_labels.unsqueeze(1)
                test_embeddings = test_embeddings.permute(0, 2, 1)
                test_outputs = model(test_inputs, test_embeddings)
                # Compute metrics
                test_outputs_binary = (torch.sigmoid(test_outputs) > 0.5).float()                 
                dice_metric(y_pred=test_outputs_binary, y=test_labels)
                iou_metric(y_pred=test_outputs_binary, y=test_labels)
                hd95_metric(y_pred=test_outputs_binary, y=test_labels)
            
            avg_test_dice_score = dice_metric.aggregate()[0].item()
            avg_test_iou_score = iou_metric.aggregate()[0].item()
            avg_test_hd95_score = hd95_metric.aggregate()[0].item()
            logger.info(f"Test - Dice Score: {avg_test_dice_score:.4f}, IoU Score: {avg_test_iou_score:.4f}, HD95 Score: {avg_test_hd95_score:.4f}")

            # Reset metrics after aggregation
            dice_metric.reset()
            iou_metric.reset()
            hd95_metric.reset()

            # Save test images
            slice_indices = [24, 28, 32, 36, 40]
            fig, axes = plt.subplots(3, len(slice_indices), figsize=(20, 10))
            for i, slice_index in enumerate(slice_indices):
                slice_input = test_inputs[0, 0, slice_index - 1].detach().cpu()
                slice_output = test_outputs_binary[0, 0, slice_index - 1].detach().cpu()
                slice_labels = test_labels[0, 0, slice_index - 1].detach().cpu()                    
                axes[0, i].imshow(slice_input.numpy(), cmap='gray')
                axes[0, i].set_title(f"Input - Slice {slice_index}")
                axes[0, i].axis('off')                    
                axes[1, i].imshow(slice_output.numpy(), cmap='gray')
                axes[1, i].set_title(f"Outputs - Slice {slice_index}")
                axes[1, i].axis('off')                    
                axes[2, i].imshow(slice_labels.numpy(), cmap='gray')
                axes[2, i].set_title(f"Labels - Slice {slice_index}")
                axes[2, i].axis('off')                    
            img_path = os.path.join(output_dir_test, f"epoch_{epoch+1}.png")
            plt.tight_layout()
            plt.savefig(img_path)
            plt.close(fig)

            # Save metrics to CSV file
            with open(csv_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([epoch + 1, 
                                 avg_train_loss, 
                                 avg_val_loss, 
                                 avg_train_dice_score, 
                                 avg_train_iou_score, 
                                 avg_train_hd95_score, 
                                 avg_val_dice_score, 
                                 avg_val_iou_score, 
                                 avg_val_hd95_score, 
                                 avg_test_dice_score, 
                                 avg_test_iou_score, 
                                 avg_test_hd95_score])


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Train Dual-Attention UNet for Medical Image Segmentation")
    parser.add_argument('dataset', type=str, choices=['radcure', 'mosmed', 'qatacov19'],
                        help="Dataset to use: 'radcure', 'mosmed', or 'qatacov19'")
    args = parser.parse_args()
    
    main(args)
