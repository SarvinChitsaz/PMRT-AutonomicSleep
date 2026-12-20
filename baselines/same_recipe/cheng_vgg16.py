# Cheng et al. 2023 (MML-DMS), closer to the paper: log-frequency amplitude spectrogram -> RGB image ("jet") -> VGG16-depth CNN
# (13 convolution layers + 3 fully connected layers; channel widths halved: 32-64-128-256-256 instead of 64-128-256-512-512).
# One CNN per modality (EEG, chin EMG) with all four heads; 5-s window (not 10 s with 1-s stride: the baselines see one window).
import torch, torch.nn as nn, torch.nn.functional as F

def jet(v):
    """Matlab/matplotlib 'jet' colormap as piecewise-linear functions; v in [0, 1] -> (B, 3, H, W)."""
    r = (1.5 - (4 * v - 3).abs()).clamp(0, 1)
    g = (1.5 - (4 * v - 2).abs()).clamp(0, 1)
    b = (1.5 - (4 * v - 1).abs()).clamp(0, 1)
    return torch.stack([r, g, b], 1)

class SpectrogramRGB(nn.Module):
    """STFT amplitude, log frequency axis (64 bins between ~0.5 Hz and Nyquist), log amplitude, linear time axis (64 frames),
       min-max scaled per sample to [0, 1], then jet colours -> RGB image 3 x 64 x 64."""
    def __init__(self, n_fft=128, hop=8, size=64, fs=125, f_lo=0.5):
        super().__init__(); self.n_fft, self.hop, self.size = n_fft, hop, size
        self.register_buffer("w", torch.hann_window(n_fft))
        freqs = torch.linspace(0, fs / 2, n_fft // 2 + 1)
        target = torch.logspace(torch.log10(torch.tensor(f_lo)), torch.log10(torch.tensor(fs / 2)), size)
        pos = torch.bucketize(target, freqs).clamp(1, len(freqs) - 1)               # linear interpolation between neighbouring bins
        lo, hi = freqs[pos - 1], freqs[pos]; a = ((target - lo) / (hi - lo)).clamp(0, 1)
        self.register_buffer("pos", pos); self.register_buffer("a", a)
    def forward(self, x):
        s = torch.stft(x.float(), self.n_fft, self.hop, window=self.w, return_complex=True).abs()      # (B, F, T)
        s = (1 - self.a)[None, :, None] * s[:, self.pos - 1] + self.a[None, :, None] * s[:, self.pos]   # (B, 64, T)
        s = torch.log1p(s)
        s = F.interpolate(s[:, None], size=(self.size, self.size), mode="bilinear", align_corners=False)[:, 0]
        mn, mx = s.amin((1, 2), keepdim=True), s.amax((1, 2), keepdim=True)
        return jet((s - mn) / (mx - mn + 1e-6))

def _block(c_in, c_out, n):
    layers = []
    for _ in range(n):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]; c_in = c_out
    return nn.Sequential(*layers, nn.MaxPool2d(2))

class ModalityVGG16(nn.Module):
    """VGG16 layout: blocks of 2, 2, 3, 3, 3 convolutions (13), then three fully connected layers (two hidden + output heads)."""
    def __init__(self, ch, heads, width=(32, 64, 128, 256, 256), fc=512):
        super().__init__(); self.ch = ch; self.spec = SpectrogramRGB()
        self.features = nn.Sequential(_block(3, width[0], 2), _block(width[0], width[1], 2), _block(width[1], width[2], 3),
                                      _block(width[2], width[3], 3), _block(width[3], width[4], 3), nn.Flatten())   # 64 -> 2 after five poolings
        self.fc = nn.Sequential(nn.Linear(width[4] * 2 * 2, fc), nn.ReLU(inplace=True), nn.Dropout(0.5),
                                nn.Linear(fc, fc), nn.ReLU(inplace=True), nn.Dropout(0.5))
        self.heads = nn.ModuleDict({k: nn.Linear(fc, n) for k, n in heads.items()})
    def forward(self, x):
        h = self.fc(self.features(self.spec(x[:, self.ch])))
        return {k: v(h) for k, v in self.heads.items()}

if __name__ == "__main__":
    HEADS = {"dis": 6, "stg": 4, "hr": 1, "lrm": 1}
    m = ModalityVGG16(0, HEADS); x = torch.randn(4, 2, 625)
    o = m(x); print({k: tuple(v.shape) for k, v in o.items()})
    print("conv layers:", sum(isinstance(l, nn.Conv2d) for l in m.modules()), "| linear (body):", sum(isinstance(l, nn.Linear) for l in m.fc), "+ heads | params:", f"{sum(p.numel() for p in m.parameters()):,}")
    im = m.spec(x[:, 0]); print("RGB image", tuple(im.shape), "min/max", float(im.min()), float(im.max()))
