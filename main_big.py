import os
import torch
import numpy as np

import function as ftn
from tqdm import tqdm
import sys

import network as ntw


# ----------- terminal save option --- #

# ----------- device config ---------- #
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using Device:', DEVICE)

# ----------- user settings ---------- #
learning_rate = 0.00001
batch_size = 32
num_training = 50000

lr_decay_factor = 0.78
lr_decay_iter = 10000
decay_start = 20000

model_save_interval = 500
pre_trained = True
# need overwrite?
overwrite = False
# if you want to overwrite: set number to overwrite
overwrite_num = 10

# ----------- restore options -------- #
brestore = False
restore_lr = 0.001
restore_iter = 15000

# ----------- model save options ----- #
model_load_path = 'D:/DL/voc_seg/model/Unet/'

model_save_path = 'D:/DL/voc_seg/model/PTPSPNet/'
model_save_path = ftn.save_path_new(model_save_path, overwrite_num = overwrite_num, overwrite = overwrite)

log_save_path = model_save_path + 'log/'
# log_file = ftn.make_log_file(log_save_path, model_name = 'Unet', batch_size = batch_size)

# ------------ model config ---------- #
# model = ftn.Unet().to(DEVICE)
# model = ftn.PSPNet().to(DEVICE)
model = ntw.PSPNet().to(DEVICE)

# ------------ make log --------------- #
log_file = model_save_path + 'log.txt'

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

log_file = open(log_file, 'w', encoding = 'utf-8')

sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)


# sys.stdout = open(log_file, 'w')
# f = open(log_file, 'w')


# ------------ labels and data path --- #
train_label = 'D:/DL/voc_seg/data/ImageSets/Segmentation/train_aug.txt'
test_label = 'D:/DL/voc_seg/data/ImageSets/Segmentation/val.txt'

data_path = 'D:/DL/voc_seg/data/JPEGImages/'
gt_path = 'D:/DL/voc_seg/data/SegmentationClassAug/'

# ------------ load data ------------- #
# train labels loading
train_label_list = ftn.read_label_list(train_label)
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
tem_ = test_data[0] # [3, 256, 256]
temp__ = test_gt[0] # [256, 256, 1]
temp = 0



optimizer = torch.optim.Adam(
    model.parameters(),
    # momentum = 0.99, # nesterov = True
    lr = learning_rate if not brestore else restore_lr,
    weight_decay = 1e-4
)

# ------------ training -------------- #
pbar = tqdm(
    range(restore_iter if brestore else 0, num_training + 1),
    ncols = 150,
    desc = 'Training'
)
labels = ftn.read_label_list(test_label)

for it in pbar:
    # transpose is already included in batch training
    batch_imgs, batch_gts = ftn.mini_batch_training_big_data(
        data_path,
        gt_path,
        train_label_list,
        batch_size = batch_size,
        size = 256,
        pre_trained = pre_trained
    )

    model.train()
    optimizer.zero_grad()
    # temnp = 0
    pred = model(torch.from_numpy(batch_imgs.astype(np.float32)).to(DEVICE))

    gt_tensor = torch.tensor(batch_gts, dtype = torch.long).to(DEVICE)
    gt_tensor = gt_tensor.squeeze()

    # testing option for loss exploding
    # print("gt dtype:", gt_tensor.dtype, "gt shape:", gt_tensor.shape)
    # print("gt min/max:", gt_tensor.min().item(), gt_tensor.max().item())
    # print("unique (sample):", torch.unique(gt_tensor)[:30])

    train_loss = torch.nn.functional.cross_entropy(pred, gt_tensor, ignore_index = 255)

    pbar.set_postfix({
        'Train Loss': train_loss.item(),
        'Lr': optimizer.param_groups[0]['lr']
    })

    train_loss.backward()
    optimizer.step()

    # temp = 0
    if it % model_save_interval == 0 and it > (restore_iter if brestore else 0):
        tqdm.write('\niteration: %d ' % it)
        tqdm.write("train loss : %f " % train_loss.item())
        tqdm.write('\nEvaluating the Model...')
        model.eval()

        accuracy_sum = 0
        mean = []
        c_matrix = np.zeros((21, 21))
        
        test_loss_sum = 0
        for itest in range(len(test_data)): #, ncols = 150, desc = 'Testing:: iter:' + str(it)):
            test_data_i = test_data[itest : itest + 1]
            test_gt_i = test_gt[itest : itest + 1]

            with torch.no_grad():
                pred = model(torch.from_numpy(test_data_i.astype(np.float32)).to(DEVICE))
                loss_pred = pred
                pred = pred.argmax(dim=1).cpu().numpy()

                loss_gt_tensor = torch.tensor(test_gt_i, dtype = torch.long).to(DEVICE)
                loss_gt_tensor = loss_gt_tensor[:, :, :, 0]

                # test_gt_tensor = torch.tensor(test_gt_i, dtype = torch.long).to(DEVICE)
                test_gt_tensor = test_gt_i[:, :, :, 0]
                test_loss = torch.nn.functional.cross_entropy(loss_pred, loss_gt_tensor, ignore_index=255)

            accuracy_sum += ftn.pixel_accuracy(pred, test_gt_tensor)

            temp_matrix = ftn.confusion_matrix_calculation(pred, test_gt_tensor)
            c_matrix = temp_matrix + c_matrix

            temp_iou = ftn.iou_per_one_image(temp_matrix)# if it != 0 else 0
            pbar.set_postfix({
                'IoU': temp_iou,
                'Accuracy': ftn.pixel_accuracy(pred, test_gt_tensor),
                'Test Loss': test_loss.item()
            })

            test_loss_sum += test_loss.item()

            # visualize and save ftn
            ftn.visualize(
                test_data_i,
                pred,
                test_gt_i,
                model_save_path,
                it,
                itest,
                iou = temp_iou,
                label = labels,
                light = True,
                pre_trained = pre_trained
            )

        mean_iou, mean_iou_list = ftn.calculate_iou(c_matrix)
        mean_iou = float(mean_iou) * 100
        # tqdm.write('\nMean IoU of Model: %f' % mean_iou)
        accuracy = accuracy_sum / len(test_data) * 100


        # tqdm.write('\nAccuracy   : %f' % accuracy)
        # tqdm.write('\nCurrent LR : %f' % optimizer.param_groups[0]['lr'])
        # tqdm.write('\nTest loss  : %f' % (test_loss_sum / len(test_data)))

        if not os.path.exists(model_save_path):
            os.mkdir(model_save_path)
        torch.save(model.state_dict(), model_save_path + 'batch_%d_model_%d.pt' % (batch_size, it))
        tqdm.write('\nMODEL SAVED.\n')

        tqdm.write(f'\nAccuracy: {accuracy:.2f}%, Test Loss: {(test_loss_sum / len(test_data)):.5f}, mIoU: {mean_iou}, LR: {optimizer.param_groups[0]['lr']}, MODEL SAVED.')

    # learning rate decay
    if it == 25000:
        optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
    if it == 40000:
        optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
    if it == 100001:
        optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1


    # # learning rate decay
    # if it == 100000:
    #     optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
    # if it == 130000:
    #     optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
    # if it == 160000:
    #     optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
    # if it == 190000:
    #     optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1
