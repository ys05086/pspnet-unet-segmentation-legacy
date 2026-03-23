import torch
import torchvision.models as models

class ResNet(torch.nn.Module):
    def __init__(self, version = 50, dilation = False):
        super(ResNet, self).__init__()
        self.version = str(version)
        self.bottleneck = False if str(version) == '18' or str(version) == '34' else True
        self.versions = {
            '18': [2, 2, 2, 2],
            '34': [3, 4, 6, 3],
            '50': [3, 4, 6, 3],
            '101': [3, 4, 23, 3],
            '152': [3, 8, 36, 3]
        }
        self.in_ch = [64, 128, 256, 512]

        self.input_conv = torch.nn.Conv2d(
            in_channels = 3,
            out_channels = 64,
            kernel_size = 7,
            stride = 2,
            padding = 1,
            bias = False
        )

        self.maxpool = torch.nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)

        # resnet structure

        self.dilation_factor = [2, 4]


    def make_layer(self, i):
        # get the information of layer
        layers = self.versions[self.version]
        model = torch.nn.ModuleList()

        for _ in range(layers[i]):
            model.append()

        return model

    def forward(self, x):
        x = self.input_conv(x)
        x = self.maxpool(x)
        return x

class StageBlock(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size = 3, stride = 1, dilation = 1, padding = 1, bias = False):
        super(StageBlock, self).__init__()

    def forward(self, x):
        return x

class BasicBlock(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_szie = 3, stride = 1, padding = 1, bias = False):
        super(BasicBlock, self).__init__()
        self.conv = torch.nn.Sequential(
            conv_bn_relu(in_ch, out_ch, kernel_szie, stride, padding, bias = bias),
            conv_bn_relu(out_ch, out_ch, kernel_szie, stride = 1, padding = 1, bias = bias),
        )
        # self.projection = torch.nn.Conv2d(in_ch, out_ch, kernel_size = 1, stride = stride, padding = 1, bias = bias)

    def forward(self, x):
        residual = x
        x = self.conv(x)
        x = residual + x
        return x

class Bottleneck(torch.nn.Module):
    expansion = 4
    def __init__(self, in_ch, mid_ch, expansion = expansion, kernel_size = 3, dilation = 1, stride = 1, padding = 1, bias = False):
        super(Bottleneck, self).__init__()

        self.relu = torch.nn.ReLU()
        self.proj = True if in_ch != expansion * mid_ch else False

        self.conv1 = torch.nn.Conv2d(in_ch, mid_ch, kernel_size = 1, stride = 1, padding = 0, bias = bias)
        self.bn1 = torch.nn.BatchNorm2d(mid_ch)

        self.conv2 = conv_bn_relu(mid_ch, mid_ch, kernel_size = kernel_size, stride = stride, dilation = dilation, padding = padding, bias = bias)

        self.conv3 = torch.nn.Conv2d(mid_ch, mid_ch * expansion, kernel_size = 1, stride = 1, padding = 0, bias = bias)
        self.bn3 = torch.nn.BatchNorm2d(mid_ch * expansion)

        if self.proj:
            self.projection = torch.nn.Conv2d(in_ch, mid_ch * expansion, kernel_size = 1, stride = 1, padding = 0, bias = bias)

    def forward(self, x):
        residual = self.projection(x) if self.proj else x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = residual + x

        # out_ch = x.shape[1]
        x = self.relu(x)
        return x# , out_ch

class PreActive(torch.nn.Module):
    def __init__(self):
        super(PreActive, self).__init__()

    def forward(self, x):
        return x

class conv_bn_relu(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, dilation = 1, padding=1, bias=False):
        super(conv_bn_relu, self).__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, dilation, bias=bias),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU()
        )
    def forward(self, x):
        return self.conv(x)