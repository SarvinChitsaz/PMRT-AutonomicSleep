# Baselines (EEGNet, AttnSleep, TinySleepNet) with the SAME training recipe as PMRT
import torch.nn as nn, torch.nn.functional as F
N_FFT, HOP, MODALITIES = 128, 8, {'eeg': 0, 'emg': 1}
HEADS = {'dis': len(M.DISORDERS), 'stg': len(M.STAGES), 'hr': 1, 'lrm': 1}
# source: notebooks/final/pmrt_baselines_tinysleepnet_kaggle.ipynb, cell 4
# Cheng et al. 2023 (MML-DMS): STFT spectrogram -> one VGG-style CNN per modality -> fusion NN with two hidden layers of 128
class Spectrogram(nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer("w", torch.hann_window(N_FFT))
    def forward(self, x):
        s = torch.log1p(torch.stft(x, N_FFT, HOP, window=self.w, return_complex=True).abs())
        s = (s - s.mean((1, 2), keepdim=True)) / (s.std((1, 2), keepdim=True) + 1e-6)
        return s[:, None]

def vgg_block(c_in, c_out, n):
    layers = []
    for _ in range(n):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]; c_in = c_out
    return nn.Sequential(*layers, nn.MaxPool2d(2))

HEADS = {"dis": len(M.DISORDERS), "stg": len(M.STAGES), "hr": 1, "lrm": 1}

class ModalityCNN(nn.Module):
    def __init__(self, ch):
        super().__init__(); self.ch = ch; self.spec = Spectrogram()
        self.features = nn.Sequential(vgg_block(1, 32, 2), vgg_block(32, 64, 2), vgg_block(64, 128, 3), vgg_block(128, 256, 3),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Dropout(0.5))
        self.heads = nn.ModuleDict({k: nn.Linear(256, n) for k, n in HEADS.items()})
    def forward(self, x):
        h = self.features(self.spec(x[:, self.ch]))
        return {k: v(h) for k, v in self.heads.items()}

class FusionNN(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(inplace=True), nn.Linear(128, 128), nn.ReLU(inplace=True))
        self.heads = nn.ModuleDict({k: nn.Linear(128, n) for k, n in HEADS.items()})
    def forward(self, z):
        h = self.body(z)
        return {k: v(h) for k, v in self.heads.items()}

def level1_vector(out):
    return torch.cat([F.softmax(out["dis"].float(), 1), F.softmax(out["stg"].float(), 1), out["hr"].float(), out["lrm"].float()], 1)

def loss_fn(out, y):
    l = F.cross_entropy(out["stg"].float(), y["stg"]) + F.mse_loss(out["hr"][:, 0].float(), y["hr"]) + F.mse_loss(out["lrm"][:, 0].float(), y["lrm"])
    if (y["dis"] != M.IGNORE).any(): l = l + F.cross_entropy(out["dis"].float(), y["dis"], ignore_index=M.IGNORE)
    return l

# source: notebooks/final/pmrt_baselines_tinysleepnet_kaggle.ipynb, cell 5
# Deep EEG baselines - architectures adapted to 5-s windows at 125 Hz: EEGNet (2018), AttnSleep (2021), TinySleepNet (2020, sequence model)
class Heads(nn.Module):
    def __init__(self, d):
        super().__init__(); self.h = nn.ModuleDict({k: nn.Linear(d, n) for k, n in HEADS.items()})
    def forward(self, z): return {k: v(z) for k, v in self.h.items()}

class EEGNet(nn.Module):
    def __init__(self, C=2, F1=8, D=2, F2=16, k=64, p=0.25):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1),
                                nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
                                nn.AvgPool2d((1, 4)), nn.Dropout(p))
        self.b2 = nn.Sequential(nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
                                nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)),
                                nn.Dropout(p), nn.Flatten())
        with torch.no_grad(): n = self.b2(self.b1(torch.zeros(2, 1, C, 625))).shape[1]
        self.head = Heads(n)
    def forward(self, x): return self.head(self.b2(self.b1(x[:, None])))

def conv_bn(ci, co, k, s=1, act=nn.ReLU):
    return nn.Sequential(nn.Conv1d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm1d(co), act())

class SEResidual(nn.Module):
    def __init__(self, ci, co, r=4):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(ci, co, 1, bias=False), nn.BatchNorm1d(co), nn.ReLU(inplace=True),
                                  nn.Conv1d(co, co, 1, bias=False), nn.BatchNorm1d(co))
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(co, max(co // r, 4)), nn.ReLU(inplace=True),
                                nn.Linear(max(co // r, 4), co), nn.Sigmoid())
        self.down = nn.Sequential(nn.Conv1d(ci, co, 1, bias=False), nn.BatchNorm1d(co))
    def forward(self, x):
        h = self.body(x); return F.relu(h * self.se(h)[:, :, None] + self.down(x))

class AttnSleep(nn.Module):
    def __init__(self, afr=30, d_model=80, heads=5, layers=2, p=0.5):
        super().__init__()
        self.b1 = nn.Sequential(conv_bn(1, 64, 50, 6, nn.GELU), nn.MaxPool1d(8, 2, 4), nn.Dropout(p),
                                conv_bn(64, 128, 8, 1, nn.GELU), conv_bn(128, 128, 8, 1, nn.GELU), nn.MaxPool1d(4, 4, 2))
        self.b2 = nn.Sequential(conv_bn(1, 64, 200, 25, nn.GELU), nn.MaxPool1d(4, 2, 2), nn.Dropout(p),
                                conv_bn(64, 128, 7, 1, nn.GELU), conv_bn(128, 128, 7, 1, nn.GELU), nn.MaxPool1d(2, 2, 1))
        self.drop = nn.Dropout(p); self.afr = SEResidual(128, afr)
        with torch.no_grad(): t = self.b1(torch.zeros(2, 1, 625)).shape[-1] + self.b2(torch.zeros(2, 1, 625)).shape[-1]
        self.proj = nn.Linear(t, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 120, 0.1, batch_first=True)
        self.tce = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = Heads(afr * d_model)
    def forward(self, x):
        e = x[:, :1]; h = self.drop(torch.cat([self.b1(e), self.b2(e)], -1))
        h = self.tce(self.proj(self.afr(h)))
        return self.head(h.flatten(1))

class TinySleepNet(nn.Module):
    def __init__(self, C=2, h=128, p=0.5):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(C, 128, 32, 4, 16, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                                 nn.MaxPool1d(4, 4, 2), nn.Dropout(p),
                                 conv_bn(128, 128, 8), conv_bn(128, 128, 8), conv_bn(128, 128, 8),
                                 nn.MaxPool1d(4, 4, 2), nn.Flatten(), nn.Dropout(p))
        with torch.no_grad(): n = self.cnn.eval()(torch.zeros(2, C, 625)).shape[1]
        self.cnn.train()
        self.lstm = nn.LSTM(n, h, batch_first=True)
        self.drop = nn.Dropout(p)
        self.head = Heads(h)
    def forward(self, x, mask):
        f = self.cnn(x)
        V = f.new_zeros(*mask.shape, f.shape[1]); V[mask] = f
        o, _ = self.lstm(V)
        return self.head(self.drop(o)[mask])

DEEP = {"eegnet2018": {"make": EEGNet, "seq": False,
                       "paper": "EEGNet (Lawhern et al. 2018, J Neural Eng) - EEG + chin EMG as 2 channels"},
        "attnsleep2021": {"make": AttnSleep, "seq": False,
                          "paper": "AttnSleep (Eldele et al. 2021, IEEE TNSRE) - EEG, multi-resolution CNN + AFR + attention"},
        "tinysleepnet2020": {"make": TinySleepNet, "seq": True,
                             "paper": "TinySleepNet (Supratak & Guo 2020, EMBC) - EEG + chin EMG as 2 channels, CNN + LSTM over 12 windows (60 s)"}}
for tag_, c_ in DEEP.items():
    m_ = c_["make"]().to(DEV).eval()
    with torch.no_grad():
        o_ = m_(torch.randn(24, 2, 625, device=DEV), torch.ones(2, 12, dtype=torch.bool, device=DEV)) if c_["seq"] else m_(torch.randn(4, 2, 625, device=DEV))
    print(f"{tag_:18s} {sum(p.numel() for p in m_.parameters()) / 1e6:.2f} M parameters | outputs {[tuple(v.shape) for v in o_.values()]}")
    del m_


class BaselineWrap(nn.Module):
    # gives a baseline the interface of PMRT: forward(x, mask) -> {hr, rmssd, dis, stg}; trained by the same train_fold, loss, EMA, augmentation and checkpoints
    def __init__(self, net, seq):
        super().__init__(); self.net, self.seq = net, seq
    def forward(self, x, mask):
        o = self.net(x, mask) if self.seq else self.net(x)
        return {"hr": o["hr"][:, 0], "rmssd": o["lrm"][:, 0], "dis": o["dis"], "stg": o["stg"]}

def make_model(C, L):
    b = C.get("baseline")
    if b is None: return M.PMRTTemporal(L=L, stage_head=USE_STAGE_HEAD, **C.get("model", {}))
    if b == "cheng2023": return BaselineWrap(ModalityCNN(0), False)          # preflight only: one modality network
    return BaselineWrap(DEEP[b]["make"](), DEEP[b]["seq"])
print("make_model ready")