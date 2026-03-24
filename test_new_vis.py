import os
import torch
import numpy as np

import function as ftn
from tqdm import tqdm
import sys
import matplotlib
import torchvision.models as models

resnet50 = models.resnet50(weights = models.ResNet50_Weights.DEFAULT)
resnet101 = models.resnet101(weights = models.ResNet101_Weights.DEFAULT)

import network as ntw

matplotlib.use('TkAgg')

import matplotlib.pyplot as plt

# ----------- device config ---------- #
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using Device:', DEVICE)

class Tee:
    def __init__(self, console, file):
        self.file = file
        self.console = console

    def write(self, message):
        if '\r' in message:
            self.console.write(message)
        else:
            self.console.write(message)
            self.file.write(message)
            self.file.flush()

    def flush(self):
        self.console.flush()
        self.file.flush()

# ----------- user settings ---------- #
pre_trained = True
model_name = 'batch_32_model_50000.pt'
model_name_path = '50_pretrained'

# ----------- model config ----------- #
# model_save_path = 'D:/DL/voc_seg/model/Models/101_pretrained/'
model_save_path = 'D:/DL/voc_seg/model/PTPSPNet/00/'
# save_path = 'D:/DL/voc_seg/model/Models/101_pretrained/batch_32_model_50000.pt'
save_path = 'D:/DL/voc_seg/model/PTPSPNet/00/batch_32_model_50000.pt'

model = ntw.PSPNet(resnet = resnet50).to(DEVICE)

# checkpoint = torch.load(save_path, map_location=DEVICE)

# print("--- [Check] Saved File Keys ---")
# for i, key in enumerate(checkpoint.keys()):
#     if i < 10: print(key)
# print(f"Total keys in file: {len(checkpoint.keys())}")

# model = ftn.PSPNet().to(DEVICE)
model.load_state_dict(torch.load(save_path, map_location=DEVICE)) # model_save_path + model_name
model.eval()

# ------------ labels and data path --- #
train_label = 'D:/DL/voc_seg/data/ImageSets/Segmentation/train_aug.txt'
test_label = 'D:/DL/voc_seg/data/ImageSets/Segmentation/val.txt'

data_path = 'D:/DL/voc_seg/data/JPEGImages/'
gt_path = 'D:/DL/voc_seg/data/SegmentationClassAug/'

# test data
test_data, test_gt = ftn.load_test_data_only(
    data_path,
    gt_path,
    test_label,
    size = 256,
    pre_trained = pre_trained
)

# ------------ normalization --------- #
# ------------ change shape ---------- #
test_data = np.transpose(test_data, (0, 3, 1, 2)) / 255
# data type change
test_data  = test_data.astype(np.float32)
# test_gt = np.transpose(test_gt, (0, 3, 1, 2))
tem_ = test_data[0] # [3, 256, 256]
temp__ = test_gt[0] # [256, 256, 1]
temp = 0

pbar = tqdm(
    range(len(test_data)),
    ncols = 150,
    desc = 'Test'
)

accuracy_sum = 0
mean = []
c_matrix = np.zeros((21, 21))

labels = ftn.read_label_list(test_label)

test_loss_sum = 0
for itest in pbar:
    test_data_i = test_data[itest : itest + 1]
    test_gt_i = test_gt[itest : itest + 1]

    with torch.no_grad():
        pred = model(torch.from_numpy(test_data_i.astype(np.float32)).to(DEVICE))
        # print(np.shape(pred))
        pred = pred.argmax(dim = 1).cpu().numpy()
        # print(np.shape(pred))
        test_gt_tensor = test_gt_i[:, :, :, 0]


    accuracy_sum += ftn.pixel_accuracy(pred, test_gt_tensor)

    temp_matrix = ftn.confusion_matrix_calculation(pred, test_gt_tensor)
    c_matrix = c_matrix + temp_matrix

    temp_iou = ftn.iou_per_one_image(temp_matrix)
    pbar.set_postfix({
        'IoU': temp_iou,
        'Accuracy': ftn.pixel_accuracy(pred, test_gt_tensor)
    })

    ftn.visualize(
        test_data_i,
        pred,
        test_gt_i,
        model_save_path,
        it = model_name_path,
        itest = itest,
        iou = temp_iou,
        label = labels,
        light = True,
        pre_trained = pre_trained
    )

mean_iou, mean_iou_list = ftn.calculate_iou(c_matrix)
mean_iou = float(mean_iou) * 100
print('mIoU: ', mean_iou)












