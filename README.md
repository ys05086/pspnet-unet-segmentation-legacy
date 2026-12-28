# Semantic Segmentation - PSPNet & U-Net

PSPNet and U-Net implemented from scratch in PyTorch for semantic segmentation on PASCAL VOC 2012.
I trained them from scratch and with ImageNet pre-trained encoders, and compared the results. I wrote all the code.

[한국어 설명](#한국어-설명)


## Introduction
- Semantic segmentation predicts a class for every pixel of an image. Here there are 21 classes: 20 objects and the background.
- The whole pipeline is implemented: data loading, augmentation, models, training loop, mIoU evaluation, and visualization.


## Used Language / Frameworks / Library
- Python
- PyTorch, torchvision (only for the pre-trained encoders)
- NumPy, OpenCV, Matplotlib, tqdm


## Models
### PSPNet
- Backbone: ResNet-50 or ResNet-101. Stages 3 and 4 use dilated convolution instead of downsampling, so the feature map stays at 1/8 of the input.
- Pyramid Pooling Module: average pooling to 1x1, 2x2, 3x3 and 6x6, then 1x1 conv, bilinear upsampling, and concatenation with the backbone output.
- Output: 21 channels, upsampled back to the input size.

### U-Net
- Encoder and decoder with skip connections (concatenation).
- Upsampling with transposed convolution (kernel 2x2, stride 2).

### With pre-trained encoders
- PSPNet uses ResNet-50 / ResNet-101 from torchvision, and U-Net uses VGG-16 with BatchNorm. The other parts are the same code I wrote.


## Files
| File | Contents |
|---|---|
| `function.py` | Models trained from scratch, data loading, augmentation, mIoU, visualization |
| `network.py` | Models with pre-trained encoders |
| `main_big.py` | PSPNet training |
| `main_Unet.py` | U-Net training |
| `test_new_vis.py` | Testing and visualizing a saved model |


## Training
| Setting | PSPNet | U-Net |
|---|---|---|
| Learning rate, from scratch | 5e-4 | 1e-3 |
| Learning rate, pre-trained | 1e-5 | 1e-5 |
| Iterations | 50k | 50k |
| LR schedule | x0.1 at 25k and 40k | x0.1 at 25k and 40k |
| Mini-batch size | 32 | 16 |

<!-- TODO: 지금 main_Unet.py에는 70k iteration, 30k / 45k / 60k에서 감소로 되어 있음. 아래 표의 U-Net 결과가 어느 설정인지 확인하기 -->

- Data: PASCAL VOC 2012, trained on `train_aug.txt` and tested on `val.txt`. Images are resized to 256x256.
- Optimizer: Adam, weight decay 1e-4
- Loss: cross-entropy. The void label (255) is ignored.
- Augmentation: random horizontal flip, and random crop after padding


## Performance
mIoU on the validation set

| Model | From scratch | ImageNet pre-trained |
|---|---|---|
| U-Net | 40.35% | 69.48% (VGG-16-BN encoder) |
| PSPNet (ResNet-50) | 41.46% | 73.59% |
| PSPNet (ResNet-101) | 41.89% | **76.17%** |

- Pre-training made a much bigger difference than a deeper backbone: +32.1 points for ResNet-50, while changing the pre-trained ResNet-50 to ResNet-101 added 2.6 points.
- The two U-Net results also differ in the encoder, so that gap is not only from pre-training.
- mIoU is calculated from one 21x21 confusion matrix over the whole validation set, and this code is also written from scratch.


## How to Run
1. Prepare PASCAL VOC 2012 with the augmented labels.

   ```
   data/
     JPEGImages/
     SegmentationClassAug/
     ImageSets/Segmentation/train_aug.txt
     ImageSets/Segmentation/val.txt
   ```

2. Set `train_label`, `test_label`, `data_path`, `gt_path` and `model_save_path` in `main_big.py` (PSPNet) or `main_Unet.py` (U-Net), then run it.

   ```bash
   python main_big.py
   ```

3. To train from scratch, change the model to `ftn.PSPNet()` or `ftn.Unet()`, and set `pre_trained = False` and the learning rate in the table above.


## References
- H. Zhao, J. Shi, X. Qi, X. Wang, and J. Jia, "Pyramid Scene Parsing Network," CVPR, 2017.
- O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015.
- K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.


---


# 한국어 설명

Semantic Segmentation - PSPNet & U-Net

PSPNet과 U-Net을 PyTorch로 처음부터 직접 구현하고 PASCAL VOC 2012로 학습함.
처음부터 학습한 경우와 ImageNet으로 사전학습한 인코더를 쓴 경우를 비교함. 코드는 전부 본인이 작성함.


## 상세설명
- Semantic segmentation은 이미지의 모든 픽셀에 클래스를 예측하는 작업임. 여기서는 물체 20개와 배경, 총 21개 클래스를 다룸.
- 데이터 로딩, 증강, 모델, 학습 루프, mIoU 평가, 시각화까지 전체 파이프라인을 구현함.


## 사용된 언어 / 프레임워크 / 라이브러리
- Python
- PyTorch, torchvision (사전학습 인코더에만 사용)
- NumPy, OpenCV, Matplotlib, tqdm


## 구현한 모델
### PSPNet
- Backbone: ResNet-50 또는 ResNet-101. Stage 3, 4는 다운샘플링 대신 dilated convolution을 써서 feature map이 입력의 1/8 크기로 유지됨.
- Pyramid Pooling Module: 1x1, 2x2, 3x3, 6x6으로 average pooling한 뒤 1x1 conv와 bilinear upsampling을 거쳐 backbone 출력과 합침(concat).
- 출력: 21채널로 줄인 뒤 입력 크기로 upsampling함.

### U-Net
- Skip connection(concat)이 있는 encoder-decoder 구조
- Transposed convolution(kernel 2x2, stride 2)으로 upsampling함.

### 사전학습 인코더 버전
- PSPNet은 torchvision의 ResNet-50 / ResNet-101을, U-Net은 BatchNorm이 있는 VGG-16을 인코더로 사용함. 나머지 부분은 직접 구현한 코드임.


## 파일 구성
| 파일 | 내용 |
|---|---|
| `function.py` | 처음부터 학습하는 모델, 데이터 로딩, 증강, mIoU, 시각화 |
| `network.py` | 사전학습 인코더를 쓰는 모델 |
| `main_big.py` | PSPNet 학습 |
| `main_Unet.py` | U-Net 학습 |
| `test_new_vis.py` | 저장한 모델 테스트와 시각화 |


## 학습 설정
| 항목 | PSPNet | U-Net |
|---|---|---|
| Learning rate, 처음부터 학습 | 5e-4 | 1e-3 |
| Learning rate, 사전학습 | 1e-5 | 1e-5 |
| Iteration | 50k | 50k |
| LR schedule | 25k, 40k에서 x0.1 | 25k, 40k에서 x0.1 |
| 미니배치 크기 | 32 | 16 |

- 데이터: PASCAL VOC 2012. `train_aug.txt`로 학습하고 `val.txt`로 평가함. 이미지는 256x256으로 조정함.
- Optimizer: Adam, weight decay 1e-4
- Loss: Cross-entropy. void 라벨(255)은 무시함.
- 데이터 증강: 좌우 반전, padding 후 random crop


## 성능
검증 데이터 mIoU

| 모델 | 처음부터 학습 | ImageNet 사전학습 |
|---|---|---|
| U-Net | 40.35% | 69.48% (VGG-16-BN 인코더) |
| PSPNet (ResNet-50) | 41.46% | 73.59% |
| PSPNet (ResNet-101) | 41.89% | **76.17%** |

- Backbone을 깊게 하는 것보다 사전학습의 효과가 훨씬 컸음. ResNet-50은 사전학습으로 32.1%p 올랐고, 사전학습한 ResNet-50을 ResNet-101로 바꿨을 때는 2.6%p 올랐음.
- U-Net의 두 결과는 인코더 구조도 다르기 때문에, 차이가 사전학습에서만 나온 것은 아님. 다만 어느정도 유의미한 차이가 있을 것이라고 추론이 가능함.
- mIoU는 검증 데이터 전체를 하나의 21x21 confusion matrix로 모아 계산하고, 이 코드도 직접 구현함.


## 실행 방법
1. PASCAL VOC 2012와 증강 라벨을 준비함.

   ```
   data/
     JPEGImages/
     SegmentationClassAug/
     ImageSets/Segmentation/train_aug.txt
     ImageSets/Segmentation/val.txt
   ```

2. `main_big.py`(PSPNet) 또는 `main_Unet.py`(U-Net)에서 `train_label`, `test_label`, `data_path`, `gt_path`, `model_save_path`를 정하고 실행함.

   ```bash
   python main_big.py
   ```

3. 처음부터 학습하려면 모델을 `ftn.PSPNet()` 또는 `ftn.Unet()`으로 바꾸고, `pre_trained = False`와 위 표의 learning rate를 설정함.
