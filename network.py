# unet implementation
# pspnet implementation
import torch
import torchvision.models as models
import torch.nn.functional as F
# import resnet

# Pre trained ResNet Data
resnet101 = models.resnet101(weights = models.ResNet101_Weights.DEFAULT)

resnet50 = models.resnet50(weights = models.ResNet50_Weights.DEFAULT)

# print(resnet50)

# Vgg Net
vgg_net = models.vgg13_bn(weights = models.VGG13_BN_Weights.DEFAULT).features
vgg16 = models.vgg16_bn(weights = models.VGG16_BN_Weights.DEFAULT).features

# PSPNet
class PSPNet(torch.nn.Module):
    def __init__(self, num_classes = 21, size = 256, resnet = resnet50):
        super(PSPNet, self).__init__()
        self.size = size
        # self.cnn = resnet.ResNet(version = 50)
        # self.cnn = resnet50
        self.resnet = resnet

        # self.input = torch.nn.Sequential(
        #     resnet.conv1,
        #     resnet.bn1,
        #     resnet.relu,
        #     resnet.maxpool
        # )
        self.input = torch.nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2

        self.layer3 = resnet.layer3
        for n, m in self.layer3.named_modules():
            if 'conv2' in n:
                m.dilation, m.padding, m.stride = (2, 2), (2, 2), (1, 1)
            elif 'downsample.0' in n:
                m.stride = (1, 1)

        self.layer4 = resnet.layer4
        for n, m in self.layer4.named_modules():
            if 'conv2' in n:
                m.dilation, m.padding, m.stride = (4, 4), (4, 4), (1, 1)
            elif 'downsample.0' in n:
                m.stride = (1, 1)

        self.ppm = PPM(in_ch = 2048, div_rate = 4)

        # up sampling
        self.conv1 = torch.nn.Sequential(
            conv_bn_relu(4096, 512),
            torch.nn.Dropout(0.1),
            torch.nn.Conv2d(512, num_classes, kernel_size = 1,)
        )

    def forward(self, x):
        x = self.input(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.ppm(x)
        x = self.conv1(x)
        x = F.interpolate(
            x,
            size = (self.size, self.size),
            mode = 'bilinear',
            align_corners = False
        )
        return x

# Pyramid Pooling Module
class PPM(torch.nn.Module):
    def __init__(self, in_ch, div_rate = 4):
        super(PPM, self).__init__()

        self.relu = torch.nn.ReLU()

        self.gap_1 = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.conv1 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1, bias = False)
        self.bn1 = torch.nn.BatchNorm2d(in_ch // div_rate)

        self.gap_2 = torch.nn.AdaptiveAvgPool2d((2, 2))
        self.conv2 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1, bias = False)
        self.bn2 = torch.nn.BatchNorm2d(in_ch // div_rate)

        self.gap_3 = torch.nn.AdaptiveAvgPool2d((3, 3))
        self.conv3 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1, bias = False)
        self.bn3 = torch.nn.BatchNorm2d(in_ch // div_rate)

        self.gap_4 = torch.nn.AdaptiveAvgPool2d((6, 6))
        self.conv4 = torch.nn.Conv2d(in_ch, in_ch // div_rate, kernel_size = 1, bias = False)
        self.bn4 = torch.nn.BatchNorm2d(in_ch // div_rate)

    def forward(self, x):
        residual = x
        H, W = x.shape[-2:]
        g1 = self.gap_1(x)
        g1 = self.conv1(g1)
        g1 = self.bn1(g1)
        g1 = self.relu(g1)
        g1 = F.interpolate(
            g1,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        g2 = self.gap_2(x)
        g2 = self.conv2(g2)
        g2 = self.bn2(g2)
        g2 = self.relu(g2)
        g2 = F.interpolate(
            g2,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        g3 = self.gap_3(x)
        g3 = self.conv3(g3)
        g3 = self.bn3(g3)
        g3 = self.relu(g3)
        g3 = F.interpolate(
            g3,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )

        g4 = self.gap_4(x)
        g4 = self.conv4(g4)
        g4 = self.bn4(g4)
        g4 = self.relu(g4)
        g4 = F.interpolate(
            g4,
            size = (H, W),
            mode = 'bilinear',
            align_corners = False
        )
        x = torch.cat((residual, g4, g3, g2, g1), dim = 1)
        return x

# class PTResBlock(torch.nn.Module):
#     def __init__(self, in_ch, out_ch, resnet):

# Unet using VGG - 16
class Unet16(torch.nn.Module):
    def __init__(self, vgg16 = vgg16, num_classes = 21):
        super(Unet16, self).__init__()
        self.encoder0 = Encoder16(start_block = 0, vgg16 = vgg16)
        self.encoder1 = Encoder16(start_block = 1, vgg16 = vgg16)
        self.encoder2 = Encoder16(start_block = 2, vgg16 = vgg16)
        self.encoder3 = Encoder16(start_block = 3, vgg16 = vgg16)
        self.encoder4 = Encoder16(start_block = 4, vgg16 = vgg16)

        self.bridge = torch.nn.Sequential(
            conv_bn_relu(512, 1024),
            conv_bn_relu(1024, 1024)
        )

        self.up = torch.nn.ConvTranspose2d(1024, 512, kernel_size = 2, stride = 2, bias = False)

        self.decoder0 = Decoder(512 + 512, 512, last = True)
        self.decoder1 = Decoder(512 + 512, 512, last = False)
        self.decoder2 = Decoder(256 + 256, 256, last = False)
        self.decoder3 = Decoder(128 + 128, 128, last = False)

        self.decoder4 = torch.nn.Sequential(
            conv_bn_relu(128, 64),
            conv_bn_relu(64, 64)
        )
        self.output = torch.nn.Conv2d(64, num_classes, kernel_size = 1, bias = False)

    def forward(self, x):
        x, skip0 = self.encoder0(x)
        x, skip1 = self.encoder1(x)
        x, skip2 = self.encoder2(x)
        x, skip3 = self.encoder3(x)
        x, skip4 = self.encoder4(x)

        x = self.bridge(x)
        x = self.up(x)

        x = self.decoder0(x, skip4)
        x = self.decoder1(x, skip3)
        x = self.decoder2(x, skip2)
        x = self.decoder3(x, skip1)
        x = torch.cat((x, skip0), dim = 1)
        x = self.decoder4(x)
        x = self.output(x)

        return x

class Encoder16(torch.nn.Module):
    def __init__(self, start_block = 0, vgg16 = vgg16):
        super(Encoder16, self).__init__()
        st_index = [0, 7, 14, 24, 34, 44]
        index = st_index[start_block]
        next = st_index[start_block + 1]
        self.last = next - 1
        self.conv = torch.nn.ModuleList([])
        for i in range(index, next):
            self.conv.append(vgg16[i])

    def forward(self, x):
        for layer in self.conv:
            if layer == self.conv[-1]:
                skip_x = x
            x = layer(x)
        return x, skip_x

# Unet
class Unet(torch.nn.Module):
    def __init__(self, vgg_net = vgg_net, num_classes = 21):
        super(Unet, self).__init__()
        self.encoder1 = Encoder(start_block = 0, vgg_net = vgg_net)
        self.encoder2 = Encoder(start_block = 1, vgg_net = vgg_net)
        self.encoder3 = Encoder(start_block = 2, vgg_net = vgg_net)
        self.encoder4 = Encoder(start_block = 3, vgg_net = vgg_net)
        self.encoder5 = Encoder(start_block = 4, vgg_net = vgg_net) # skip connection : 16, 16, 512
        # after maxpooling : 8, 8, 512

        self.bridge = torch.nn.Sequential(
            torch.nn.Conv2d(512, 1024, kernel_size = 3, padding = 1, bias = False),
            torch.nn.BatchNorm2d(1024),
            torch.nn.ReLU(),
            torch.nn.Conv2d(1024, 1024, kernel_size = 3, padding = 1, bias = False),
            torch.nn.BatchNorm2d(1024),
            torch.nn.ReLU()
        )

        self.up = torch.nn.ConvTranspose2d(1024, 512, kernel_size = 4, stride = 2, padding = 1, bias = False)

        # concat here

        self.decoder0 = Decoder(512 + 512, 512, last = True)
        self.decoder1 = Decoder(512 + 512, 512, last = False)
        self.decoder2 = Decoder(256 + 256, 256, last = False)
        self.decoder3 = Decoder(128 + 128, 128, last = False)

        # concat here

        self.decoder4 = torch.nn.Sequential(
            torch.nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU()
        )

        self.output = torch.nn.Conv2d(64, num_classes, kernel_size = 1, stride = 1, bias = False)

    def forward(self, x):
        x, skip_x1 = self.encoder1(x) # [B, 3, 256, 256] -> [B, 64, 128, 128]
        x, skip_x2 = self.encoder2(x) # [B, 64, 128, 128] -> [B, 128, 64, 64]
        x, skip_x3 = self.encoder3(x) # [B, 128, 64, 64] -> [B, 256, 32, 32]
        x, skip_x4 = self.encoder4(x) # [B, 256, 32, 32] -> [B, 512, 16, 16]
        x, skip_x5 = self.encoder5(x) # [B, 512, 16, 16] -> [B, 512, 8, 8]

        x = self.bridge(x) # 8, 8, 512 input to 8, 8, 1024 output
        x = self.up(x) # 16, 16, 512 output

        x = self.decoder0(x, skip_x5) # 32, 32 / C : 512
        x = self.decoder1(x, skip_x4) # 64, 64 / C : 512
        x = self.decoder2(x, skip_x3) # 128, 128 / C : 256
        x = self.decoder3(x, skip_x2) # 256, 256 / C : 128

        x = torch.cat((x, skip_x1), dim = 1)

        x = self.decoder4(x)
        x = self.output(x)
        return x

class Encoder(torch.nn.Module):
    def __init__(self, start_block = 0, vgg_net = vgg_net):
        super(Encoder, self).__init__()

        number = [0, 7, 14, 21, 28]
        index = number[start_block]

        self.relu = torch.nn.ReLU()

        self.conv1 = vgg_net[index]
        self.bn1 = vgg_net[index + 1]
        # index + 2 relu
        self.conv2 = vgg_net[index + 3]
        self.bn2 = vgg_net[index + 4]
        # index + 5 relu
        self.maxpool = vgg_net[index + 6]

        self.vggnet = torch.nn.ModuleList()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        skip = x
        x = self.maxpool(x)
        return x, skip

class Decoder(torch.nn.Module):
    def __init__(self, in_ch, out_ch, last = False, bias = False):
        super(Decoder, self).__init__()
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, out_ch, kernel_size = 3, padding = 1, bias = bias),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU()
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(out_ch, out_ch, kernel_size = 3, padding = 1, bias = bias),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU()
        )
        self.up_conv = torch.nn.ConvTranspose2d(
            out_ch,
            out_ch if last else out_ch // 2,
            kernel_size = 4,
            stride = 2,
            padding = 1,
            bias = bias
        )

    def forward(self, x, skip_x):
        x = torch.cat((x, skip_x), 1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.up_conv(x)
        return x

class conv_bn_relu(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size = 3, stride = 1, padding = 1, bias = False):
        super(conv_bn_relu, self).__init__()

        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size = kernel_size,
                stride = stride,
                padding = padding,
                bias = bias),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU()
        )
    def forward(self, x):
        return self.conv(x)