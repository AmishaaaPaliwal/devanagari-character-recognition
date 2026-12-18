"""Neural network models: MLP (baseline), CNN (improved), plain/residual deep nets."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NUM_CLASSES


# =====================================================================
# M1. MLP baseline (Prince Ch 3-4): flatten 32x32 = 1024 pixels
# =====================================================================
class MLP(nn.Module):
    def __init__(self, hidden=(512, 256), dropout=0.0, num_classes=NUM_CLASSES):
        super().__init__()
        layers, d_in = [], 32 * 32
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d_in = h
        layers.append(nn.Linear(d_in, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


# =====================================================================
# M2/M3. CNN (Prince Ch 10). use_bn / dropout switch the regularisers on.
# =====================================================================
def _conv(c_in, c_out, use_bn):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(c_out))
    layers.append(nn.ReLU())
    return layers


class CNN(nn.Module):
    """[conv32-conv32-pool] [conv64-conv64-pool] [conv128-pool] -> FC256 -> 46"""

    def __init__(self, use_bn=False, dropout=0.0, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            *_conv(1, 32, use_bn), *_conv(32, 32, use_bn), nn.MaxPool2d(2),     # 32 -> 16
            *_conv(32, 64, use_bn), *_conv(64, 64, use_bn), nn.MaxPool2d(2),    # 16 -> 8
            *_conv(64, 128, use_bn), nn.MaxPool2d(2),                            # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =====================================================================
# M4. ResNet (Prince Ch 11). residual=False gives the matching PLAIN network
#     with exactly the same layers, so the only difference is the skip path.
#     Depth = 6n + 2 (n=3 -> 20 layers).
# =====================================================================
class Block(nn.Module):
    def __init__(self, c_in, c_out, stride, residual, use_bn):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(c_out) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(c_out) if use_bn else nn.Identity()
        self.shortcut = nn.Identity()
        if residual and (stride != 1 or c_in != c_out):
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=not use_bn),
                nn.BatchNorm2d(c_out) if use_bn else nn.Identity(),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)  # the skip connection: h_{k+1} = h_k + f(h_k)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, n=3, widths=(16, 32, 64), residual=True, use_bn=True,
                 dropout=0.0, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 3, 1, 1, bias=not use_bn),
                                  nn.BatchNorm2d(widths[0]) if use_bn else nn.Identity(),
                                  nn.ReLU())
        blocks, c_in = [], widths[0]
        for stage, c_out in enumerate(widths):
            for i in range(n):
                stride = 2 if (stage > 0 and i == 0) else 1
                blocks.append(Block(c_in, c_out, stride, residual, use_bn))
                c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                                  nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


# =====================================================================
# Initialisation schemes (Prince Ch 7)
# =====================================================================
def init_weights(model: nn.Module, scheme: str = "default"):
    """'default' = PyTorch default; 'he' = Kaiming normal (variance 2/fan_in);
    'xavier' = Glorot normal; 'small' = N(0, 0.01^2) for every weight."""
    if scheme == "default":
        return model
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if scheme == "he":
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif scheme == "xavier":
                nn.init.xavier_normal_(m.weight)
            elif scheme == "small":
                nn.init.normal_(m.weight, 0.0, 0.01)
            else:
                raise ValueError(scheme)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, **kw) -> nn.Module:
    """Name -> model. Used by the notebooks and by the web UI to rebuild the saved model."""
    if name == "mlp":
        return MLP(**kw)
    if name == "cnn":
        return CNN(**kw)
    if name == "resnet":
        return ResNet(**kw)
    raise ValueError(name)
