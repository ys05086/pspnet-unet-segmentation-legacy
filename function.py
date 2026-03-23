import os
import random

import torch
import numpy as np
import cv2
from torchvision.models.resnet import Bottleneck
from torchvision.models.vision_transformer import Encoder # ?
from tqdm import tqdm
import matplotlib
matplotlib.use('TkAgg')
import torch.nn.functional as F

import matplotlib.pyplot as plt

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# print('Using Device:', DEVICE)

CMAP = [[0, 0, 0], [0, 0, 128], [0, 128, 0],
                [0, 128, 128], [128, 0, 0],[128, 0, 128],
                [128, 128, 0], [128, 128, 128], [0, 0, 64],
                [0, 0, 192], [0, 128, 64], [0, 128, 192],
                [128, 0, 64], [128, 0, 192], [128, 128, 64],
                [128, 128, 192], [0, 64, 0], [0, 64, 128],
                [0, 192, 0], [0, 192, 128], [128, 64, 0]] # 21 classes

def decode_seg_map(pred, cmap = CMAP):
    # pred: [H, W]
    # h, w = pred.shape # :2
    h, w = 256, 256
    color = np.zeros((h, w, 3), dtype = np.uint8)
    for cls in range(len(cmap)):
        mask = pred == cls
        color[mask] = cmap[cls]
    return color

def unnormalize_img(img, mean, std, light = True):
    cpy_img = img.copy()
    if not light:
        for c in range(3):
            cpy_img[c] = cpy_img[c] * std[c] + mean[c]
    else:
        pass
        # for c in range(3):
        #     cpy_img[c] = cpy_img[c] * 255
    cpy_img = np.transpose(cpy_img, (1, 2, 0)) # 256, 256, 3
    cpy_img = np.clip(cpy_img, 0, 1)
    return cpy_img

def visualize(img, pred, gt, path, it, itest, iou, label, light = True, pre_trained = False, vis = False):
    mean = [0.40783504, 0.44266855, 0.45633068]
    std = [0.28117204, 0.2651683, 0.26859252]
    if path[-1] != '/':
        path += '/'

    if os.path.exists(path + str(it) + '/'):
        pass
    else:
        os.mkdir(path + str(it))

    if path[-1] != '/':
        path += '/'

    path = path + str(it) + '/'

    img_np = img[0]
    img_vis = unnormalize_img(img_np, mean, std, light = light)
    # print(np.shape(img_vis))
    # if not pre_trained:
    #     img_vis = cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB)
    # img_vis = cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB) if pre_trained else img_vis

    pred_np = pred[0]
    # print(np.shape(pred_np))
    gt_np = gt[0]
    gt_np = gt_np.squeeze()
    # print(np.shape(gt_np))

    pred_color = decode_seg_map(pred_np, CMAP)
    gt_color = decode_seg_map(gt_np, CMAP)

    plt.figure(figsize = (12, 4))
    plt.suptitle(f'Sample {itest}')

    plt.subplot(1, 3, 1)
    plt.title("Input")
    plt.imshow(img_vis)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("GT")
    plt.imshow(gt_color)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Prediction")
    plt.imshow(pred_color)
    plt.axis("off")

    iou = str(iou)
    iou = iou[:5]
    plt.tight_layout()
    file_name = path + label[itest] + '_' + iou + '.png'
    plt.savefig(file_name) #, bbox_inches='tight'
    plt.close()
    # plt.show()

    return None

def read_label(label_path, data_path, size=256, mode='.jpg', prefix='Loading Data...', is_gt = False, pre_trained = False):
    f = open(label_path, 'r')
    lines = f.readlines()
    len_data = len(lines)
    imgs = np.zeros((len_data, size, size, 3), dtype=np.uint8)
    for it in tqdm(range(len_data), ncols=120, desc=prefix):
        name = lines[it].strip()
        img = cv2.imread(os.path.join(data_path, name + mode))

        img = cv2.resize(
            img,
            (size, size),
            interpolation=cv2.INTER_LINEAR if not is_gt else cv2.INTER_NEAREST
            )
        if pre_trained and not is_gt:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imgs[it, :, :, :] = img
    if is_gt:
        imgs = imgs[:, :, :, 0:1]
    return imgs

def read_label_list(label_path):
    f = open(label_path, 'r')
    lines = f.readlines()
    len_label = len(lines)
    labels = []
    for it in range(len_label):
        name = lines[it].strip()
        labels.append(name)
    return labels

def load_data(data_path, gt_path, train_label, test_label, size = 256):
    # load label form label and load img from path
    train_data = read_label(
        train_label,
        data_path,
        size = size,
        prefix = 'Train Data'
        )
    train_gt = read_label(
        train_label,
        gt_path,
        size = size,
        mode = '.png',
        prefix = 'Train Gt',
        is_gt = True
        )
    test_data = read_label(
        test_label,
        data_path,
        size = size,
        prefix = 'Test Data'
        )
    test_gt = read_label(
        test_label,
        gt_path,
        size = size,
        mode = '.png',
        prefix = 'Test Gt',
        is_gt = True
        )
    print('\nData Loaded')
    return train_data, train_gt, test_data, test_gt

def load_test_data_only(data_path, gt_path, test_label, size = 256, pre_trained = False):
    # load label from label and load img from path
    test_data = read_label(
        test_label,
        data_path,
        size = size,
        prefix = 'Test Data',
        is_gt = False,
        pre_trained = pre_trained
    )
    test_gt = read_label(
        test_label,
        gt_path,
        size = size,
        mode = '.png',
        prefix = 'Test Gt',
        is_gt = True,
        pre_trained = False
    )
    print('\nTest Data Loaded')
    return test_data, test_gt

def save_path_new(path, overwrite_num = 0,overwrite = True):
    if path[-1] != '/':
        path += '/'
    for n in range(overwrite_num if overwrite else 0, 100):
        num = ('0' + str(n)) if 10 > n >= 0 else str(n)
        new_path = path + num + '/'
        if os.path.exists(new_path):
            if overwrite:
                return new_path
            else:
                continue
        else:
            os.mkdir(new_path)
            return new_path
    return None

def save_file_name(path, it, label, overwrite = True, model = 'Unet'):
    new_path = save_path_new(path, overwrite)
    # f = open(new_path + 'image_saving.txt', 'w+')
    file_name = new_path + model + '_' + str(it) + '_' + label[it] + '.png'
    return file_name # the

def make_log_file(path, model_name, batch_size):
    if path[-1] != '/':
        path += '/'

    log_file = 'batch_' + str(batch_size) + '_' + model_name
    log_file = log_file + '.txt'

    if not os.path.exists(path):
        os.mkdir(path)

    if not os.path.exists(path + log_file):
        f = open(path + log_file, 'w+')
    else:
        f = open(path + log_file, 'w')
    return f

class DataPreprocessing():
    def __init__(self, train_imgs, test_imgs):
        super(DataPreprocessing, self).__init__()
        self.train_imgs = train_imgs.astype(np.float32)
        self.test_imgs = test_imgs.astype(np.float32)
        self.mean = np.mean(train_imgs / 255, axis = (0, 1, 2), dtype = np.float32)
        self.std = np.std(train_imgs / 255, axis = (0, 1, 2), dtype = np.float32)

    # def mean_std_calculation(self, train_imgs):
    #     images = train_imgs / 255
    #     mean = np.mean(images, axis = (0, 1, 2))
    #     std = np.std(images, axis = (0, 1, 2))
    #     return mean, std

    def normalize(self):
        print('\nNormalizing Data...')
        train_images = self.train_imgs / 255.0
        test_images = self.test_imgs / 255.0

        train_images = (train_images.astype(np.float32) - self.mean) / self.std
        test_images = (test_images.astype(np.float32) - self.mean) / self.std

        print("\nNormalized Succesfully")
        return train_images, test_images

    def normalize_light(self, transpose_test = True):
        print('\nNormalizing(light) Data...')
        train_imgs = self.train_imgs / 255.0
        test_imgs = (np.transpose(self.test_imgs, (0, 3, 1, 2)) / 255.0) if transpose_test else (self.test_imgs / 255.0)
        print('\nNormalized(light) Data.')
        return train_imgs, test_imgs


def confusion_matrix_calculation(pred, gt, size = 256, total_class = 21):
    # input size = [1, size, size]
    # making image to (size, size) => squeeze
    pred = np.squeeze(pred)
    gt = np.squeeze(gt)

    c_matrix = np.zeros((total_class, total_class))

    for i in range(size):
        for j in range(size):
            if pred[i][j] == gt[i][j]:
                c_matrix[pred[i][j]][pred[i][j]] += 1
            else:
                # row: gt , column: pred img value
                # there is 255 value
                if gt[i][j] == 255:
                    # c_matrix[0][pred[i][j]] += 1
                    continue
                else:
                    c_matrix[gt[i][j]][pred[i][j]] += 1
    return c_matrix

def cal_union(c_matrix, i):
    union = 0
    for j in range(c_matrix.shape[0]):
        union = union + c_matrix[i][j] + c_matrix[j][i]
    union = union - c_matrix[i][i]
    # if union < 0:
    #     print("!! MINUS DETECTED !!")
    return union

def calculate_iou(c_matrix):
    # intersection for diagonal, union for row and column
    mean_iou = []
    for i in range(c_matrix.shape[0]):
        iou = 0
        union = 0
        iou = c_matrix[i][i]
        union = cal_union(c_matrix, i)
        mean_iou.append(iou / union)
    return sum(mean_iou) / c_matrix.shape[0], mean_iou

def iou_per_one_image(temp_c_matrix):
    mean_iou = []
    for i in range(temp_c_matrix.shape[0]):
        if temp_c_matrix[i][0] == 0:
            continue
        iou = 0
        union = 0
        iou = temp_c_matrix[i][i]
        union = cal_union(temp_c_matrix, i)
        if union == 0:
            return 0
        else:
            mean_iou.append(iou / union)
    if len(mean_iou) == 0:
        return 0
    return sum(mean_iou) / len(mean_iou)

def IoU_new(pred, gt, size = 256, total_class = 21):
    pred_layer = []
    gt_layer = []
    intersection = []
    sum = 0
    arr_sum = []

    for i in range(total_class):
        # detect_lyaer = torch.ones(
        #     (1, size, size),
        #     dtype=torch.uint8,
        #     device=DEVICE
        # ) * i
        detect_layer = np.ones(
            (1, size, size),
            dtype = np.uint8
        ) * i

        inter = (pred == detect_layer) & (gt == detect_layer)

        pred_region = (pred == detect_layer)

        gt_region = (gt == detect_layer)

        intersection.append(np.count_nonzero(inter))
        pred_layer.append(np.count_nonzero(pred_region))
        gt_layer.append(np.count_nonzero(gt_region))

        arr_sum.append(cal_IoU(pred_layer[i], gt_layer[i], intersection[i]))
        if intersection[i] == 0 and gt_layer[i] != 0:
            arr_sum[i] = 1
        else:
            sum += cal_IoU(pred_layer[i], gt_layer[i], intersection[i])

        denom = np.count_nonzero(arr_sum)
        mean = sum / denom

        return mean

def cal_IoU(P, T, intersection):
    if T == 0:
        return 0
    else:
        return intersection / (P + T - intersection)

def IoU(pred, gt, size = 256, total_class = 21):
    pred_layer = []
    gt_layer = []
    intersection = []
    sum = 0
    arr_sum = []

    for i in range(total_class):
        detect_lyaer = torch.ones(
            (1, size, size),
            dtype=torch.uint8,
            device=DEVICE
        ) * i

        inter = (pred == detect_lyaer) & (gt == detect_lyaer)

        pred_region = (pred == detect_lyaer)

        gt_region = (gt == detect_lyaer)

        intersection.append(torch.count_nonzero(inter))
        pred_layer.append(torch.count_nonzero(pred_region))
        gt_layer.append(torch.count_nonzero(gt_region))

        arr_sum.append(cal_IoU(pred_layer[i], gt_layer[i], intersection[i]))
        if intersection[i] == 0 and gt_layer[i] != 0:
            arr_sum[i] = 1
        else:
            sum += cal_IoU(pred_layer[i], gt_layer[i], intersection[i])

        denom = torch.count_nonzero(torch.tensor(arr_sum))
        mean = sum / denom

        return mean

def pixel_accuracy(pred, gt, size = 256):
    gt_check = pred - gt
    incorrect = np.count_nonzero(gt_check)
    accuracy = 1 - incorrect / (size * size)
    return accuracy

def change_shape(imgs):
    # [B, C, H, W] to [B, H, W, C]
    # if imgs has only
    imgs = imgs.transpose(imgs, (0, 3, 1, 2))
    return imgs

def flip(img, gt, flip_prob):
    prob = np.random.rand()
    img = np.flip(img, axis = 1) if prob > flip_prob else img
    gt = np.flip(gt, axis = 1) if prob > flip_prob else gt
    return img, gt

def rotate(img, gt, angle = 20, batch = 8):
    # if img shape [B, H, W, C]
    B, H, W, C = img.shape
    gt_C = gt.shape[-1]

    center = (W / 2, H / 2)

    rotate_matrix = cv2.getRotationMatrix2D(
        center = center,
        angle = angle,
        scale = 1
    )

    rotated_img = np.zeros_like(img)
    rotated_gt = np.zeros_like(gt)

    # print(np.shape(rotated_gt))
    for b in range(batch):
        rotated_img[b] = cv2.warpAffine(
            src = img[b],
            M = rotate_matrix,
            dsize = (W, H),
            flags = cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        rotated_gt[b] = cv2.warpAffine(
            src = gt[b],
            M = rotate_matrix,
            dsize = (W, H),
            flags = cv2.INTER_NEAREST,
            borderMode = cv2.BORDER_CONSTANT,
            borderValue = 0
        )
    return rotated_img, rotated_gt

def padding_crop(img, gt, padding, size = 256):
    # [B, H, W, C]
    B = img.shape[0]
    img_C = img.shape[3]
    gt_C = gt.shape[3]
    padded_img = np.zeros(
        (B, size + padding * 2, size + padding * 2, img_C),
        dtype = np.uint8
    )
    padded_gt = np.zeros(
        (B, size + padding * 2, size + padding * 2, gt_C),
        dtype = np.uint8
    )

    h_start = random.randint(0, padding * 2)
    h_end = h_start + size
    w_start = random.randint(0, padding * 2)
    w_end = w_start + size

    padded_img[:, padding:(padding + size), padding:(padding + size), :] = img
    padded_gt[:, padding:(padding + size), padding:(padding + size), :] = gt

    cropped_img = padded_img[:, h_start:h_end, w_start:w_end, :]
    cropped_gt = padded_gt[:, h_start:h_end, w_start:w_end, :]

    return cropped_img, cropped_gt

def data_augmentation(img, gt, padding = 10, flip_prob = 0.5, angle = 10, size = 256):
    img, gt = flip(img, gt, flip_prob)
    # img, gt = rotate(img, gt, angle = angle)
    img, gt = padding_crop(img, gt, padding = padding, size = size)
    return img, gt

def mini_batch_training(train_imgs, train_gts, batch_size, size = 256):
    batch_imgs = np.zeros((batch_size, size, size, 3))
    batch_gts = np.zeros((batch_size, size, size, 1))

    rand_num = np.random.randint(0, train_imgs.shape[0], size = batch_size)
    for it in range(batch_size):
        # shape = [B, H, W, C]
        temp = rand_num[it]
        img = train_imgs[temp]
        gt = train_gts[temp]

        batch_imgs[it, :, :, :] = img
        batch_gts[it, :, :, :] = gt

    batch_imgs, batch_gts = data_augmentation(batch_imgs, batch_gts)
    batch_imgs = np.transpose(batch_imgs, (0, 3, 1, 2)) / 255.0
    batch_gts = np.transpose(batch_gts, (0, 3, 1, 2))
    return batch_imgs, batch_gts

def mini_batch_training_big_data(data_path, gt_path, train_label, batch_size, size = 256, pre_trained = False):
    batch_imgs = np.zeros((batch_size, size, size, 3))
    batch_gts = np.zeros((batch_size, size, size, 3))

    rand_num = np.random.randint(0, len(train_label), size = batch_size)
    for it in range(batch_size):
        temp = rand_num[it]
        label = str(train_label[temp])
        img = cv2.imread(os.path.join(data_path, label + '.jpg'))
        img = cv2.resize(
            img,
            (size, size),
            interpolation = cv2.INTER_LINEAR
        )
        if pre_trained:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gt = cv2.imread(os.path.join(gt_path, label + ".png"))
        gt = cv2.resize(
            gt,
            (size, size),
            interpolation = cv2.INTER_NEAREST
        )

        batch_imgs[it, :, :, :] = img
        batch_gts[it, :, :, :] = gt
    batch_gts = batch_gts[:, :, :, 0:1]

    batch_imgs, batch_gts = data_augmentation(batch_imgs, batch_gts)
    batch_imgs = np.transpose(batch_imgs, (0, 3, 1, 2)) / 255.0
    batch_gts = np.transpose(batch_gts, (0, 3, 1, 2))

    return batch_imgs, batch_gts

# DCNN resnet
class PSPNet(torch.nn.Module):
    def __init__(self, size = 256, class_num = 21):
        super(PSPNet, self).__init__()
        # using ResNet 101 as DCNN Module
        self.cnn = ResNet50()
        # self.cnn = ResNet101()
        self.size = 256

        # in_ch =
        self.ppm = PPM(2048, div_rate = 4)

        # upsampling
        self.conv1 = torch.nn.Sequential(
            conv_bn_relu(4096, 512),
            torch.nn.Dropout(0.1),
            torch.nn.Conv2d(512, class_num, kernel_size = 1)
        )
        # self.upsample1 = psp_upsample(4096, 1024)
        # self.upsample2 = psp_upsample(1024, 256)
        # self.upsample3 = psp_upsample(256, 128)
        # self.upsample4 = psp_upsample(128, 64)
        # self.final_conv = torch.nn.Conv2d(64, class_num, kernel_size = 1, bias = False)

        # bilinear interpolation * 3

    def forward(self, x):
        x = self.cnn(x)
        x = self.ppm(x)

        # x = self.upsample1(x)
        # x = self.upsample2(x)
        # x = self.upsample3(x)
        # x = self.upsample4(x)
        # x = self.final_conv(x)

        x = self.conv1(x)
        x = F.interpolate(
            x,
            size = (self.size, self.size),
            mode = 'bilinear',
            align_corners = False
        )
        return x

class ResNet34(torch.nn.Module):
    def __init__(self, class_num = 21):
        super(ResNet34, self).__init__()

    def forward(self, x):
        return x

class ResNet50(torch.nn.Module):
    def __init__(self):
        super(ResNet50, self).__init__()
        self.in_ch = 64
        self.mid_ch = 64
        self.relu = torch.nn.ReLU()

        self.input_conv = torch.nn.Conv2d(
            in_channels = 3,
            out_channels = self.in_ch,
            kernel_size = 7,
            stride = 2,
            padding = 1,
            bias = False
        )
        # stages
        self.maxpool = torch.nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)
        self.stage1 = StageBlock(self.in_ch, self.mid_ch, num_blocks = 3, stride=1, bias=False)  # [B, 256, 64, 64]
        self.stage2 = StageBlock(self.in_ch * 4, self.mid_ch * 2, num_blocks = 4, stride=2, bias=False)  # [B, 512, 32, 32]
        self.stage3 = StageBlock_Dilation(self.in_ch * 8, self.mid_ch * 4, num_blocks = 6, dilation = 2, padding = 2,stride=1, bias=False)  # [B, 1024, 16, 16]
        self.stage4 = StageBlock_Dilation(self.in_ch * 16, self.mid_ch * 8, num_blocks = 3, dilation = 4, padding = 4, stride=1, bias=False)  # [B, 2048, 8, 8]

        # self.stage3 = StageBlock(self.in_ch * 8, self.mid_ch * 4, num_blocks = 6, stride=2, bias=False)  # [B, 1024, 16, 16]
        # self.stage4 = StageBlock(self.in_ch * 16, self.mid_ch * 8, num_blocks = 3, stride=2, bias=False)  # [B, 2048, 8, 8]

    def forward(self, x):
        x = self.input_conv(x)
        x = self.maxpool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x

class psp_upsample(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super(psp_upsample, self).__init__()
        self.conv = conv_bn_relu(in_ch, out_ch)

    def forward(self, x):
        H, W = x.shape[-2:]
        x = F.interpolate(
            x,
            (H * 2, W * 2),
            mode = 'bilinear',
            align_corners = False
        )
        return self.conv(x)

class ResNet101(torch.nn.Module):
    def __init__(self, class_num = 21):
        super(ResNet101, self).__init__()
        self.in_ch = 64
        self.mid_ch = 64
        self.relu = torch.nn.ReLU()

        # input_convolution
        # [B, C, H, W] = [B, 3, 256, 256]
        self.input_conv = torch.nn.Conv2d(
            in_channels = 3,
            out_channels = self.in_ch,
            kernel_size = 7,
            stride = 2,
            padding = 1,
            bias = False
        )
        # [B, 64, 128, 128]

        self.maxpool = torch.nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)

        # stages
        self.stage1 = StageBlock(self.in_ch, self.mid_ch, num_blocks = 3, stride = 1, bias = False) # [B, 256, 64, 64]
        self.stage2 = StageBlock(self.in_ch * 4, self.mid_ch * 2, num_blocks = 4, stride = 2, bias = False) # [B, 512, 32, 32]
        self.stage3 = StageBlock_Dilation(self.in_ch * 8, self.mid_ch * 4, num_blocks = 23, dilation = 2, padding = 2,stride=1, bias=False)  # [B, 1024, 16, 16]
        self.stage4 = StageBlock_Dilation(self.in_ch * 16, self.mid_ch * 8, num_blocks = 3, dilation = 4, padding = 4, stride=1, bias=False)  # [B, 2048, 8, 8]

    def forward(self, x):
        x = self.input_conv(x)
        x = self.maxpool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x

class ResidualBlock(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super(ResidualBlock, self).__init__()

    def forward(self, x):
        return x

class StageBlock(torch.nn.Module):
    def __init__(self, in_ch, mid_ch, num_blocks, stride = 1, rate = 4, bias = False):
        super(StageBlock, self).__init__()

        self.blocks = torch.nn.ModuleList()
        for i in range(num_blocks):
            if i == 0:
                self.blocks.append(BottleNeck(in_ch, mid_ch, stride = stride, rate = rate, bias = bias))
                # real output channel is mid * rate
            else:
                self.blocks.append(BottleNeck(mid_ch * rate, mid_ch, stride = 1, rate = rate, bias = bias))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

class StageBlock_Dilation(torch.nn.Module):
    def __init__(self, in_ch, mid_ch, num_blocks, stride = 1, dilation = 1, padding = 0, rate = 4, bias = False):
        super(StageBlock_Dilation, self).__init__()

        self.blocks = torch.nn.ModuleList()

        for i in range(num_blocks):
            if i == 0:
                self.blocks.append(BottleNeck(in_ch, mid_ch, stride = stride, dilation = dilation, padding = padding,rate = rate, bias = bias))
            else:
                self.blocks.append(BottleNeck(mid_ch * rate, mid_ch, stride = 1, dilation = 1, rate = rate, bias = bias))
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

class BottleNeck(torch.nn.Module):
    def __init__(self, in_ch, mid_ch, rate = 4, stride = 1, dilation = 1, padding = 1, bias = False):
        super(BottleNeck, self).__init__()
        self.in_ch = in_ch
        self.mid_ch = mid_ch
        self.rate = rate
        self.stride = stride

        self.relu = torch.nn.ReLU()

        self.conv1 = torch.nn.Conv2d(in_ch, mid_ch, kernel_size = 1, stride = 1, padding = 0, bias = bias)
        self.bn1 = torch.nn.BatchNorm2d(mid_ch)

        self.conv2 = torch.nn.Conv2d(mid_ch, mid_ch, kernel_size = 3, stride = stride, dilation = dilation, padding = padding, bias = bias)
        self.bn2 = torch.nn.BatchNorm2d(mid_ch)

        self.conv3 = torch.nn.Conv2d(mid_ch, mid_ch * rate, kernel_size = 1, stride = 1, padding = 0, bias = bias)
        self.bn3 = torch.nn.BatchNorm2d(mid_ch * rate)

        # projection if needed
        if in_ch < mid_ch * rate or stride == 2:
            self.projection = torch.nn.Conv2d(in_ch, mid_ch * rate, kernel_size = 1, stride = stride, bias = bias)

    def forward(self, x):
        if self.stride == 2 or (self.in_ch != self.mid_ch * self.rate):
            residual = self.projection(x)
        else:
            residual = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = x + residual
        x = self.relu(x)
        return x

class Block(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size = 3, stride = 1, padding = 1):
        super(Block, self).__init__()

    def forward(self, x):
        return x

class PPM(torch.nn.Module):
    def __init__(self, in_ch, div_rate = 4):
        super(PPM, self).__init__()
        self.relu = torch.nn.ReLU()

        self.GAP_1 = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.conv1 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1 )
        self.bn1 = torch.nn.BatchNorm2d(in_ch // div_rate)

        self.GAP_2 = torch.nn.AdaptiveAvgPool2d((2, 2))
        self.conv2 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1 )
        self.bn2 = torch.nn.BatchNorm2d(in_ch // div_rate)

        self.GAP_3 = torch.nn.AdaptiveAvgPool2d((3, 3))
        self.conv3 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1 )
        self.bn3 = torch.nn.BatchNorm2d(in_ch // div_rate)

        self.GAP_4 = torch.nn.AdaptiveAvgPool2d((6, 6))
        self.conv4 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1 )
        self.bn4 = torch.nn.BatchNorm2d(in_ch // div_rate)

    def forward(self, x):
        residual = x
        H, W = x.shape[-2:]
        g1 = self.GAP_1(x)
        g1 = self.conv1(g1)
        g1 = self.bn1(g1)
        g1 = self.relu(g1)
        g1 = torch.nn.functional.interpolate(
            g1,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        g2 = self.GAP_2(x)
        g2 = self.conv2(g2)
        g2 = self.bn2(g2)
        g2 = self.relu(g2)
        g2 = torch.nn.functional.interpolate(
            g2,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        g3 = self.GAP_3(x)
        g3 = self.conv3(g3)
        g3 = self.bn3(g3)
        g3 = self.relu(g3)
        g3 = torch.nn.functional.interpolate(
            g3,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        g4 = self.GAP_4(x)
        g4 = self.conv4(g4)
        g4 = self.bn4(g4)
        g4 = self.relu(g4)
        g4 = torch.nn.functional.interpolate(
            g4,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        x = torch.cat((residual, g4, g3, g2, g1), dim = 1)

        return x

class Unet(torch.nn.Module):
    def __init__(self, class_num = 21):
        super(Unet, self).__init__()
        self.encoder_1 = UnetEncoder(3, 64) # 256 -> 128
        self.encoder_2 = UnetEncoder(64, 128) # 128 -> 64
        self.encoder_3 = UnetEncoder(128, 256) # 64 -> 32
        self.encoder_4 = UnetEncoder(256, 512) # 32 -> 16

        self.bridge = UnetBlock(512, 1024) # 16
        self.upsampling = torch.nn.ConvTranspose2d(1024, 512, kernel_size = 2, stride = 2)

        self.decoder_1 = UnetDecoder(512 + 512, 512)
        self.decoder_2 = UnetDecoder(256 + 256, 256)
        self.decoder_3 = UnetDecoder(128 + 128, 128)
        self.unet_block = UnetBlock(128, 64)

        self.final_conv = torch.nn.Conv2d(64, class_num, kernel_size = 1)

    def forward(self, x):
        x1, x_pool1 = self.encoder_1(x)
        x2, x_pool2 = self.encoder_2(x_pool1)
        x3, x_pool3 = self.encoder_3(x_pool2)
        x4, x_pool4 = self.encoder_4(x_pool3)

        x_bridge = self.bridge(x_pool4)
        x_bridge = self.upsampling(x_bridge)

        x = self.decoder_1(x_bridge, x4)
        x = self.decoder_2(x, x3)
        x = self.decoder_3(x, x2)
        x = torch.cat((x, x1), dim = 1)
        x = self.unet_block(x)

        x = self.final_conv(x)
        return x

class UnetBlock(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size = 3, padding = 1):
        super(UnetBlock, self).__init__()
        self.conv1 = conv_bn_relu(in_ch, out_ch, kernel_size = kernel_size, padding = padding)
        self.conv2 = conv_bn_relu(out_ch, out_ch, kernel_size = kernel_size, padding = padding)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class UnetEncoder(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size = 3, padding = 1):
        super(UnetEncoder, self).__init__()
        self.unet_block = UnetBlock(in_ch, out_ch, kernel_size, padding)
        self.pool = torch.nn.MaxPool2d(kernel_size = 2, stride = 2)

    def forward(self, x):
        x = self.unet_block(x)
        x_pool = self.pool(x)
        return x, x_pool

class UnetDecoder(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size = 3, padding = 1, last = False):
        super(UnetDecoder, self).__init__()
        self.unet_block = UnetBlock(in_ch, out_ch, kernel_size, padding)
        self.up_conv = torch.nn.ConvTranspose2d(out_ch, out_ch // 2 if not last else out_ch, kernel_size = 2, stride = 2)

    def forward(self, x, skip_x):
        x = torch.cat((x, skip_x), dim = 1)
        x = self.unet_block(x)
        x = self.up_conv(x)
        return x

# base model: xception
class DeepLabNew(torch.nn.Module):
    def __init__(self, class_num=21, repeat=16):
        super(DeepLabNew, self).__init__()
        # input image size = [B, SIZE, SIZE, 3]
        # SIZE is initally 512 pixels
        self.entry = xception_entry()
        self.mid128_projection = conv_bn_relu(128, 64, kernel_size=1, padding=0)

        self.middle = torch.nn.ModuleList([xception_middle() for _ in range(repeat)])
        self.mid32_projection = conv_bn_relu(728, 128, kernel_size=1, padding=0)

        self.exit = xception_exit()
        self.exit_projection = conv_bn_relu(2048, 256, kernel_size=1, padding=0)

        self.MPPM = MPPM(2048, 512)

        self.decoder_1 = Decoder(512, 128, up_rate=2)
        self.decoder_2 = Decoder(256, 64, up_rate=4)
        self.decoder_3 = Decoder(128, 32, up_rate=4)

        self.last_conv = torch.nn.Sequential(
            conv_bn_relu(32, 32, kernel_size=3, padding=1),
            torch.nn.Conv2d(32, class_num, kernel_size=1, padding=0)
        )

    def forward(self, x):
        x, mid128 = self.entry(x)
        mid128 = self.mid128_projection(mid128)

        for layer in self.middle:
            x = layer(x)
        mid32 = self.mid32_projection(x)

        x = self.exit(x)
        # exit16 = self.exit_projection(x)

        x = self.MPPM(x)

        # x = torch.concat([x, exit16], dim = 1)
        x = self.decoder_1(x)

        x = torch.concat([x, mid32], dim=1)
        x = self.decoder_2(x)

        x = torch.concat([x, mid128], dim=1)
        x = self.decoder_3(x)

        x = self.last_conv(x)

        return x

class Decoder(torch.nn.Module):
    def __init__(self, in_ch, out_ch, up_rate=4):
        super(Decoder, self).__init__()
        self.up_rate = up_rate
        self.conv1 = conv_bn_relu(in_ch, out_ch * 2, kernel_size=3, padding=1, bias=False)
        self.conv2 = conv_bn_relu(out_ch * 2, out_ch, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        H, W = x.shape[-2:]
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.nn.functional.interpolate(
            x,
            size=(H * self.up_rate, W * self.up_rate),
            mode='bilinear',
            align_corners=False
        )
        return x


# Mixed Pyramid Pooling Module
class MPPM(torch.nn.Module):
    def __init__(self, in_ch, out_ch, at_rate=2, div_rate=7):
        super(MPPM, self).__init__()
        self.at_conv1 = conv_bn_relu(in_ch, in_ch // div_rate, kernel_size=1, padding=0)

        self.at_conv2 = atrous_conv(in_ch, in_ch // div_rate, rate=at_rate * 1)

        self.at_conv3 = atrous_conv(in_ch, in_ch // div_rate, rate=at_rate * 2)

        self.at_conv4 = atrous_conv(in_ch, in_ch // div_rate, rate=at_rate * 3)

        self.pp_1 = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.pp_1_conv = conv_bn_relu(in_ch, in_ch // div_rate, kernel_size=1, padding=0)

        self.pp_2 = torch.nn.AdaptiveAvgPool2d((2, 2))
        self.pp_2_conv = conv_bn_relu(in_ch, in_ch // div_rate, kernel_size=1, padding=0)

        self.pp_3 = torch.nn.AdaptiveAvgPool2d((3, 3))
        self.pp_3_conv = conv_bn_relu(in_ch, in_ch // div_rate, kernel_size=1, padding=0)

        self.pp_4 = torch.nn.AdaptiveAvgPool2d((6, 6))
        self.pp_4_conv = conv_bn_relu(in_ch, in_ch // div_rate, kernel_size = 1, padding = 0)

        self.projection = conv_bn_relu((in_ch // div_rate) * div_rate, out_ch, kernel_size=1, padding=0)

    def forward(self, x):
        H, W = x.shape[-2:]
        at1 = self.at_conv1(x)

        at2 = self.at_conv2(x)

        at3 = self.at_conv3(x)

        at4 = self.at_conv4(x)

        pp1 = self.pp_1(x)
        pp1 = self.pp_1_conv(pp1)
        pp1 = torch.nn.functional.interpolate(
            pp1,
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )

        pp2 = self.pp_2(x)
        pp2 = self.pp_2_conv(pp2)
        pp2 = torch.nn.functional.interpolate(
            pp2,
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )

        pp3 = self.pp_3(x)
        pp3 = self.pp_3_conv(pp3)
        pp3 = torch.nn.functional.interpolate(
            pp3,
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )

        pp4 = self.pp_4(x)
        pp4 = self.pp_4_conv(pp4)
        pp4 = torch.nn.functional.interpolate(
            pp4,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        x = torch.concat([at1, at2, at3, at4, pp1, pp2, pp3], dim=1)
        x = self.projection(x)
        return x


class conv_bn_relu(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False):
        super(conv_bn_relu, self).__init__()

        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch,
                            out_ch,
                            kernel_size=kernel_size,
                            stride=stride,
                            padding=padding,
                            bias=bias),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU()
        )

    def forward(self, x):
        return self.conv(x)


class atrous_conv(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, rate=2, stride=1, bias=False):
        super(atrous_conv, self).__init__()
        padding = (kernel_size - 1) * rate // 2  # auto padding
        self.conv = torch.nn.Conv2d(in_ch,
                                    out_ch,
                                    kernel_size=kernel_size,
                                    dilation=rate,
                                    padding=padding,
                                    stride=stride,
                                    bias=bias)
        self.bn = torch.nn.BatchNorm2d(out_ch)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class seperable_conv(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, stride=1, bias=False):
        super(seperable_conv, self).__init__()
        self.depthwise = torch.nn.Conv2d(in_ch,
                                         in_ch,
                                         kernel_size=kernel_size,
                                         padding=padding,
                                         stride=stride,
                                         groups=in_ch,
                                         bias=bias)
        self.pointwise = torch.nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
        self.bn = torch.nn.BatchNorm2d(out_ch)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class xception_entry(torch.nn.Module):
    def __init__(self, size=512, bias=False):
        # input size = 512 * 512(default)
        super(xception_entry, self).__init__()
        self.input_layer = torch.nn.Sequential(
            conv_bn_relu(3, 32, stride=2, bias=bias),  # 256 * 256
            conv_bn_relu(32, 64, stride=1, bias=bias)
        )

        self.block_1 = torch.nn.Sequential(
            seperable_conv(64, 128, bias=bias),
            seperable_conv(128, 128, bias=bias),
            seperable_conv(128, 128, stride=2, bias=bias)  # 128, 128
        )

        self.residual_1 = torch.nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=bias)
        self.bn_1 = torch.nn.BatchNorm2d(128)

        # # for skip connection
        # self.skip_conv = torch.nn.Conv2d()

        self.block_2 = torch.nn.Sequential(
            seperable_conv(128, 256, bias=bias),
            seperable_conv(256, 256, bias=bias),
            seperable_conv(256, 256, stride=2, bias=bias)  # 64, 64
        )

        self.residual_2 = torch.nn.Conv2d(128, 256, kernel_size=1, stride=2, bias=bias)
        self.bn_2 = torch.nn.BatchNorm2d(256)

        self.block_3 = torch.nn.Sequential(
            seperable_conv(256, 728, bias=bias),
            seperable_conv(728, 728, bias=bias),
            seperable_conv(728, 728, stride=2)  # 32 * 32
        )
        self.residual_3 = torch.nn.Conv2d(256, 728, kernel_size=1, stride=2, bias=bias)
        self.bn_3 = torch.nn.BatchNorm2d(728)

    def forward(self, x):
        x = self.input_layer(x)

        residual = x
        x = self.block_1(x) + self.residual_1(residual)
        x = self.bn_1(x)

        mid128 = x

        residual = x
        x = self.block_2(x) + self.residual_2(residual)
        x = self.bn_2(x)

        residual = x
        x = self.block_3(x) + self.residual_3(residual)
        x = self.bn_3(x)
        return x, mid128  # 32 * 32 and 128 * 128


class xception_middle(torch.nn.Module):
    def __init__(self, bias=False):
        super(xception_middle, self).__init__()
        self.conv = torch.nn.Sequential(
            seperable_conv(728, 728, bias=bias),
            seperable_conv(728, 728, bias=bias),
            seperable_conv(728, 728, bias=bias),
        )
        self.bn = torch.nn.BatchNorm2d(728)

    def forward(self, x):
        x = self.conv(x) + x
        return self.bn(x)


class xception_exit(torch.nn.Module):
    # input = [32 * 32]
    def __init__(self, bias=False):
        super(xception_exit, self).__init__()
        self.conv = torch.nn.Sequential(
            seperable_conv(728, 728, bias=bias),
            seperable_conv(728, 1024, bias=bias),
            seperable_conv(1024, 1024, stride=2, bias=bias)  # [16 * 16]
        )

        self.residual = torch.nn.Conv2d(728, 1024, kernel_size=1, stride=2, bias=bias)
        self.bn = torch.nn.BatchNorm2d(1024)

        self.end = torch.nn.Sequential(
            seperable_conv(1024, 1536),
            seperable_conv(1536, 1536),
            seperable_conv(1536, 2048)
        )

    def forward(self, x):
        residual = x
        x = self.conv(x) + self.residual(residual)
        x = self.bn(x)
        x = self.end(x)
        return x


# def read_label(label_path, data_path, size = 256, mode = '.jpg', prefix = 'Loading Data...', is_gt = False):
#     f = open(label_path, 'r')
#     lines = f.readlines()
#     len_data = len(lines)
#     imgs = np.zeros((len_data, size, size, 3 if not is_gt else 1), dtype=np.uint8)
#     for it in tqdm(range(len_data), ncols = 120, desc = prefix):
#         name = lines[it].strip()
#         if is_gt:
#             img = cv2.imread(os.path.join(data_path, name + mode), cv2.IMREAD_GRAYSCALE) # [256, 256]
#         else:
#             img = cv2.imread(os.path.join(data_path, name + mode))
#
#         img = cv2.resize(img,
#                          (size, size),
#                          interpolation = cv2.INTER_LINEAR if not is_gt else cv2.INTER_NEAREST
#                          )
#         if is_gt:
#             imgs[it, :, :, 0] = img
#         else:
#             imgs[it, :, :, :] = img
#     return imgs