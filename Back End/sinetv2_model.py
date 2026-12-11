import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
from collections import OrderedDict
from pathlib import Path
import glob
import base64


# ── Res2Net building blocks ──────────────────────────────────────────────────

class Bottle2neck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, scales=4, base_width=26, is_first=False):
        super().__init__()
        width = int(planes * (base_width / 64.0)) * scales
        self.conv1 = nn.Conv2d(inplanes, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        if scales == 1 or is_first:
            self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)
        self.convs = nn.ModuleList([nn.Conv2d(width // scales, width // scales, 3, stride=stride, padding=1, bias=False) for _ in range(scales - 1)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width // scales) for _ in range(scales - 1)])
        self.conv3 = nn.Conv2d(width, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.scales = scales
        self.width = width // scales
        self.is_first = is_first

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        sp = self.relu(self.bns[0](self.convs[0](spx[0])))
        spo = [sp]
        for i in range(1, self.scales - 1):
            if self.is_first:
                sp = spx[i]
            else:
                sp = sp + spx[i]
            sp = self.relu(self.bns[i](self.convs[i](sp)))
            spo.append(sp)
        if self.is_first:
            spo.append(self.pool(spx[self.scales - 1]))
        else:
            spo.append(spx[self.scales - 1])
        out = self.relu(self.bn3(self.conv3(torch.cat(spo, 1))))
        if self.downsample:
            identity = self.downsample(x)
        return out + identity


class Res2Net(nn.Module):
    def __init__(self, layers=(3, 4, 6, 3), scales=4, base_width=26):
        super().__init__()
        planes = [int(64 * (base_width / 64.0)) * scales] * 4
        self.inplanes = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(Bottle2neck, 64,  layers[0], scales=scales, base_width=base_width, is_first=True)
        self.layer2 = self._make_layer(Bottle2neck, 128, layers[1], stride=2, scales=scales, base_width=base_width)
        self.layer3 = self._make_layer(Bottle2neck, 256, layers[2], stride=2, scales=scales, base_width=base_width)
        self.layer4 = self._make_layer(Bottle2neck, 512, layers[3], stride=2, scales=scales, base_width=base_width)
        self.fc = nn.Linear(512 * Bottle2neck.expansion, 1000)

    def _make_layer(self, block, planes, blocks, stride=1, scales=4, base_width=26, is_first=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.AvgPool2d(stride, stride=stride, ceil_mode=True),
                nn.Conv2d(self.inplanes, planes * block.expansion, 1, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample, scales=scales, base_width=base_width, is_first=is_first)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, scales=scales, base_width=base_width))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x1, x2, x3, x4


# ── RFB module ───────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    def __init__(self, in_c, out_c, k, s=1, p=0, d=1, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=p, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class RFB(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.branch0 = nn.Sequential(ConvBnRelu(in_c, out_c, 1))
        self.branch1 = nn.Sequential(
            ConvBnRelu(in_c, out_c, 1),
            ConvBnRelu(out_c, out_c, (1, 3), p=(0, 1)),
            ConvBnRelu(out_c, out_c, (3, 1), p=(1, 0)),
            ConvBnRelu(out_c, out_c, 3, p=3, d=3),
        )
        self.branch2 = nn.Sequential(
            ConvBnRelu(in_c, out_c, 1),
            ConvBnRelu(out_c, out_c, (1, 5), p=(0, 2)),
            ConvBnRelu(out_c, out_c, (5, 1), p=(2, 0)),
            ConvBnRelu(out_c, out_c, 3, p=5, d=5),
        )
        self.branch3 = nn.Sequential(
            ConvBnRelu(in_c, out_c, 1),
            ConvBnRelu(out_c, out_c, (1, 7), p=(0, 3)),
            ConvBnRelu(out_c, out_c, (7, 1), p=(3, 0)),
            ConvBnRelu(out_c, out_c, 3, p=7, d=7),
        )
        self.conv_cat = ConvBnRelu(4 * out_c, out_c, 3, p=1)
        self.conv_res = ConvBnRelu(in_c, out_c, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv_cat(torch.cat([self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)], 1)) + self.conv_res(x))


# ── Neighbor Connection Decoder ──────────────────────────────────────────────

class NCD(nn.Module):
    def __init__(self, channel=32):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_upsample1 = ConvBnRelu(channel, channel, 3, p=1)
        self.conv_upsample2 = ConvBnRelu(channel, channel, 3, p=1)
        self.conv_upsample3 = ConvBnRelu(channel, channel, 3, p=1)
        self.conv_upsample4 = ConvBnRelu(channel, channel, 3, p=1)
        self.conv_upsample5 = ConvBnRelu(2 * channel, 2 * channel, 3, p=1)
        self.conv_concat2 = ConvBnRelu(2 * channel, 2 * channel, 3, p=1)
        self.conv_concat3 = ConvBnRelu(3 * channel, 3 * channel, 3, p=1)
        self.conv4 = ConvBnRelu(3 * channel, 3 * channel, 3, p=1)
        self.conv5 = nn.Conv2d(3 * channel, 1, 1)

    def forward(self, x1, x2, x3):
        x1_up  = self.conv_upsample1(F.interpolate(x1, size=x2.shape[2:], mode='bilinear', align_corners=True))
        x2_1   = x1_up * x2
        x1_up2 = self.conv_upsample2(F.interpolate(x1, size=x3.shape[2:], mode='bilinear', align_corners=True))
        x2_up  = self.conv_upsample3(F.interpolate(x2, size=x3.shape[2:], mode='bilinear', align_corners=True))
        x3_1   = x1_up2 * x2_up * x3
        x2_2   = self.conv_concat2(torch.cat([x2_1, self.conv_upsample4(F.interpolate(x1, size=x2.shape[2:], mode='bilinear', align_corners=True))], 1))
        x3_2   = self.conv_concat3(torch.cat([x3_1, self.conv_upsample5(F.interpolate(x2_2, size=x3.shape[2:], mode='bilinear', align_corners=True))], 1))
        return self.conv5(self.conv4(x3_2))


# ── Group-Reversal Attention ─────────────────────────────────────────────────

class GRA(nn.Module):
    def __init__(self, channel, subchannel):
        super().__init__()
        self.group = channel // subchannel
        self.conv = nn.Sequential(nn.Conv2d(channel + self.group, channel, 3, padding=1), nn.ReLU(inplace=True))
        self.score = nn.Conv2d(channel, 1, 3, padding=1)

    def forward(self, x, y):
        b, c, h, w = x.shape
        y_expand = y.expand(b, self.group, h, w)
        x_cat = torch.cat([x, y_expand], 1)
        x_out = self.conv(x_cat)
        score = self.score(x_out)
        return x_out, score


class ReverseStage(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.weak_gra = GRA(channel, channel)
        self.medium_gra = GRA(channel, 8)
        self.strong_gra = GRA(channel, 1)

    def forward(self, x, y):
        y = F.interpolate(y, size=x.shape[2:], mode='bilinear', align_corners=True)
        y_rev = -1 * (torch.sigmoid(y)) + 1
        _, y1 = self.weak_gra(x, y_rev)
        _, y2 = self.medium_gra(x, y1)
        _, y3 = self.strong_gra(x, y2)
        return y3


# ── Full SINet-V2 ─────────────────────────────────────────────────────────────

class SINetV2(nn.Module):
    def __init__(self, channel=32):
        super().__init__()
        self.resnet = Res2Net()
        self.rfb2_1 = RFB(512,  channel)
        self.rfb3_1 = RFB(1024, channel)
        self.rfb4_1 = RFB(2048, channel)
        self.NCD = NCD(channel)
        self.RS5 = ReverseStage(channel)
        self.RS4 = ReverseStage(channel)
        self.RS3 = ReverseStage(channel)
        self.upsample = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)

    def forward(self, x):
        _, x2, x3, x4 = self.resnet(x)
        x2_rfb = self.rfb2_1(x2)
        x3_rfb = self.rfb3_1(x3)
        x4_rfb = self.rfb4_1(x4)
        y_ncd = self.NCD(x4_rfb, x3_rfb, x2_rfb)
        y5 = self.RS5(x4_rfb, y_ncd)
        y4 = self.RS4(x3_rfb, y5)
        y3 = self.RS3(x2_rfb, y4)
        return F.interpolate(y3, scale_factor=8, mode='bilinear', align_corners=True)


# ── Wrapper class ─────────────────────────────────────────────────────────────

class SINetV2Model:
    def __init__(self, device):
        self.device = device
        self.model = None
        self.img_size = 352
        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        search_patterns = [
            str(Path(__file__).parent.parent / "Net_epoch_best.pth"),
            str(Path(__file__).parent.parent.parent / "COD10K Trained model" / "*.pth"),
            str(Path(__file__).parent.parent.parent / "**" / "*.pth"),
        ]
        self.model_path = None
        for pattern in search_patterns:
            matches = glob.glob(pattern, recursive=True)
            if matches:
                self.model_path = matches[0]
                break

    async def load_model(self):
        if self.model_path is None:
            raise FileNotFoundError("No .pth model file found.")
        self.model = SINetV2(channel=32).to(self.device)
        state_dict = torch.load(self.model_path, map_location=self.device)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        new_sd = OrderedDict()
        for k, v in state_dict.items():
            new_sd[k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k] = v
        self.model.load_state_dict(new_sd)
        self.model.eval()
        print(f"Loaded model from: {self.model_path}")

    async def predict(self, image_bgr, confidence_threshold=0.1):
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(Image.fromarray(image_rgb)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = torch.sigmoid(self.model(img_tensor))[0, 0].cpu().numpy()

        mask = (pred * 255).astype(np.uint8)
        mask_blur = cv2.GaussianBlur(mask, (5, 5), 0)
        _, thresh = cv2.threshold(mask_blur, int(confidence_threshold * 255), 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.dilate(cv2.erode(thresh, kernel), kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = image_bgr.shape[:2]
        sx, sy = w / self.img_size, h / self.img_size

        detections = []
        for c in contours:
            if cv2.contourArea(c) < 50:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            region = pred[y:y + bh, x:x + bw]
            confidence = float(region.mean()) if region.size > 0 else 0.0
            mask_region = thresh[y:y + bh, x:x + bw]
            _, buf = cv2.imencode('.png', mask_region)
            detections.append({
                'bbox': [int(x * sx), int(y * sy), int((x + bw) * sx), int((y + bh) * sy)],
                'confidence': confidence,
                'mask': base64.b64encode(buf).decode()
            })

        detections.sort(key=lambda d: d['confidence'], reverse=True)
        return detections
