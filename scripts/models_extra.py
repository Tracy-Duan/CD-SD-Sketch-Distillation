import os
"""Extra Architectures & Feature-KD Wrappers for Phase-1 Final Submission Strengthening:
  1. SketchANet28: 28x28-adapted Sketch-a-Net (Yu et al., IJCV 2017) with large early receptive fields (7x7 -> 5x5 -> 3x3x3 + 2 FC)
  2. SketchANetWithProjector: SketchANet28 + training-only 512->512 semantic projector for CD-SD
  3. StudentFitNets: SketchResNet + linear hint regressor (Romero et al., ICLR 2015) for L2 feature regression
"""
import torch
from torch import nn
import torch.nn.functional as F
import sys
from pathlib import Path

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
if str(ORIG_ROOT) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(ORIG_ROOT))

from train_research import SketchResNet


class SketchANet28(nn.Module):
    """Faithful 28x28 adaptation of Sketch-a-Net (Yu et al., IJCV 2017):
    Preserves Sketch-a-Net's hallmark large early filters (7x7, 5x5), three stacked 3x3 convs
    with max-pooling, and two 512-d FC layers with Dropout(0.5), adding BatchNorm for stable AdamW training.
    """

    def __init__(self, num_classes: int = 125, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            # Conv1: large 7x7 receptive field (stride 1 preserves 28x28 strokes) -> MaxPool -> 14x14
            nn.Conv2d(1, 64, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv2: 5x5 receptive field -> MaxPool -> 7x7
            nn.Conv2d(64, 128, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv3-5: three stacked 3x3 convs -> MaxPool -> 3x3
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 7->3
        )
        self.fc6 = nn.Sequential(
            nn.Linear(256 * 3 * 3, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fc7 = nn.Sequential(
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fc8 = nn.Linear(512, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        h = self.fc6(h)
        h = self.fc7(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc8(self.forward_features(x))


class SketchANetWithProjector(nn.Module):
    """SketchANet28 + training-only semantic projector (discarded at inference)."""

    def __init__(self, num_classes: int = 125, dropout: float = 0.5, proj_dim: int = 512):
        super().__init__()
        self.backbone = SketchANet28(num_classes=num_classes, dropout=dropout)
        self.projector = nn.Sequential(
            nn.Linear(512, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.SiLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        h = self.backbone.forward_features(x)
        logits = self.backbone.fc8(h)
        if not return_feat:
            return logits
        v = F.normalize(self.projector(h), dim=-1)
        return logits, v


class StudentFitNets(nn.Module):
    """External Feature-KD Baseline: FitNets (Romero et al., ICLR 2015) L2 hint regression.
    Uses the identical SketchResNet backbone (width=64, dropout=0.25) with a linear hint regressor
    W_reg: R^384 -> R^512 trained under unnormalized squared L2 regression ||W_reg(h_s) - v_t||_2^2.
    Regressor is discarded at inference (zero extra inference cost).
    """

    def __init__(self, num_classes: int = 125, width: int = 64, dropout: float = 0.25, hint_dim: int = 512):
        super().__init__()
        self.backbone = SketchResNet(num_classes=num_classes, width=width, dropout=dropout)
        self.hint_reg = nn.Linear(width * 6, hint_dim)

    def forward(self, x: torch.Tensor, return_hint: bool = False):
        h = self.backbone.stem(x)
        h = self.backbone.stage1(h)
        h = self.backbone.stage2(h)
        h = self.backbone.stage3(h)
        h = self.backbone.stage4(h)
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        logits = self.backbone.fc(self.backbone.drop(pooled))
        if not return_hint:
            return logits
        return logits, self.hint_reg(pooled)
