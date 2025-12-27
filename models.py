# wesadfl/models.py
import torch
import torch.nn as nn

class DepthwiseSeparableConv1D(nn.Module):
    def __init__(self, in_ch, out_ch, k=7, s=1, p=None):
        super().__init__()
        if p is None: p = k // 2
        self.depth = nn.Conv1d(in_ch, in_ch, kernel_size=k, stride=s, padding=p, groups=in_ch, bias=False)
        self.point = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU(inplace=True)
    def forward(self, x):
        x = self.depth(x); x = self.point(x); x = self.bn(x)
        return self.act(x)

class FastCNN1D(nn.Module):
    def __init__(self, in_ch, n_classes, width=128, dropout=0.1):
        super().__init__()
        c1, c2, c3 = width//2, width, width*2
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, c1, 5, padding=2, bias=False),
            nn.BatchNorm1d(c1),
            nn.SiLU(inplace=True)
        )
        self.block1 = DepthwiseSeparableConv1D(c1, c2, k=7, s=2)
        self.block2 = DepthwiseSeparableConv1D(c2, c2, k=7, s=1)
        self.block3 = DepthwiseSeparableConv1D(c2, c3, k=5, s=2)
        self.block4 = DepthwiseSeparableConv1D(c3, c3, k=5, s=1)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, n_classes)
        )
    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        return self.head(x)

class CNNLSTM(nn.Module):
    def __init__(self, in_ch, n_classes, width=128, lstm_dim=128, dropout=0.1):
        super().__init__()
        c1, c2, c3 = width//2, width, width*2
        self.cnn = nn.Sequential(
            nn.Conv1d(in_ch, c1, 5, padding=2, bias=False),
            nn.BatchNorm1d(c1),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv1D(c1, c2, k=7, s=2),
            DepthwiseSeparableConv1D(c2, c2, k=7, s=1),
            DepthwiseSeparableConv1D(c2, c3, k=5, s=2),
        )
        self.lstm = nn.LSTM(input_size=c3, hidden_size=lstm_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(lstm_dim*2, n_classes))
    def forward(self, x):
        x = self.cnn(x)         # (B, C3, T')
        x = x.transpose(1, 2)   # (B, T', C3)
        x, _ = self.lstm(x)
        x = x.mean(dim=1)
        return self.head(x)
