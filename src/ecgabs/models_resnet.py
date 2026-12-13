"""Parameter-matched 1D ResNet trunk for the apples-to-apples comparison.

Input (250-sample beat), six-feature RR branch, 32-unit head and dropout 0.2 match
ECGAbstainNet. Only the convolutional trunk changes.

Channel widths (14, 24) were chosen to bring the trainable count within +/-10%
of ECGAbstainNet's 16,084. The assertion below checks this at import.

Downsampling confound: ECGAbstainNet uses max pooling; this trunk uses a stride-2
convolution in stage 2. Report this difference with the architecture comparison.
"""
import torch
import torch.nn as nn

N_RR = 6
N_CLASSES = 4
C1 = 14
C2 = 24
REFERENCE_PARAMS = 16_084
LOWER = int(round(REFERENCE_PARAMS * 0.90))
UPPER = int(round(REFERENCE_PARAMS * 1.10))


class BasicBlock1d(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU(inplace=True)
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm1d(c_out))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ECGResNet(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, C1, 7, padding=3, bias=False),
            nn.BatchNorm1d(C1), nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(BasicBlock1d(C1, C1), BasicBlock1d(C1, C1))
        self.stage2 = nn.Sequential(BasicBlock1d(C1, C2, stride=2), BasicBlock1d(C2, C2))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.rr = nn.Sequential(nn.Linear(N_RR, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(C2 + 16, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, N_CLASSES))

    def embed(self, x, rr):
        h = self.stage2(self.stage1(self.stem(x.unsqueeze(1))))
        h = self.pool(h).squeeze(-1)
        return torch.cat([h, self.rr(rr)], dim=1)

    def forward(self, x, rr):
        return self.head(self.embed(x, rr))


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def breakdown(model: ECGResNet) -> dict:
    return {name: count_trainable(mod) for name, mod in
            [("stem", model.stem), ("stage1", model.stage1), ("stage2", model.stage2),
             ("rr_branch", model.rr), ("head", model.head)]}


def assert_parameter_match(model: ECGResNet) -> int:
    n = count_trainable(model)
    if not LOWER <= n <= UPPER:
        raise AssertionError(f"ECGResNet has {n} trainable parameters; "
                             f"required [{LOWER}, {UPPER}]. {breakdown(model)}")
    return n


if __name__ == "__main__":
    m = ECGResNet()
    n = assert_parameter_match(m)
    print(f"ECGResNet trainable parameters: {n} (required [{LOWER}, {UPPER}])")
    print("breakdown:", breakdown(m))
    print("output shape:", tuple(m(torch.zeros(3, 250), torch.zeros(3, N_RR)).shape))