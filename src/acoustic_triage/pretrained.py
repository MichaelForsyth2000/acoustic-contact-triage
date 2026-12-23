"""CNN14 from PANNs: a network its authors trained on about 5,000 hours of everyday sounds.

Kong et al., "PANNs", 2020. Weights: https://zenodo.org/records/3987831 (CC BY 4.0).
Layer names match the published file, so its weights drop straight in. We only want
the 2,048 numbers it uses to describe a sound, not its own 527 answers.
Like our clips, it works at 32,000 samples a second.
"""
import torch
import torch.nn.functional as F
from torch import nn

WINDOW, HOP, MELS = 1_024, 320, 64
SIZE = 2_048


class ConvBlock(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv1 = nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels_out)
        self.bn2 = nn.BatchNorm2d(channels_out)

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class CNN14(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.zeros(WINDOW // 2 + 1, MELS))
        self.register_buffer("window", torch.hann_window(WINDOW))
        self.bn0 = nn.BatchNorm2d(MELS)
        sizes = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(sizes[i], sizes[i + 1]))
        self.fc1 = nn.Linear(2_048, SIZE)

    def forward(self, sound):
        """(clips, samples) in, (clips, 2048) out."""
        spectrum = torch.stft(sound, WINDOW, HOP, window=self.window, return_complex=True)
        power = spectrum.real**2 + spectrum.imag**2
        level = 10 * torch.log10((power.transpose(1, 2) @ self.mel).clamp(min=1e-10))
        x = self.bn0(level.transpose(1, 2)[..., None])  # (clips, pitch, time, 1)
        x = x.permute(0, 3, 2, 1)  # (clips, 1, time, pitch)
        for i in range(1, 7):
            x = getattr(self, f"conv_block{i}")(x)
            if i < 6:
                x = F.avg_pool2d(x, 2)
        x = x.mean(dim=3)
        return F.relu(self.fc1(x.amax(dim=2) + x.mean(dim=2)))


def load_cnn14(path):
    """Build the network and fill it with the published weights."""
    # Old PyTorch files can run code when opened, so download_pretrained.py checks
    # the file against the published checksum and re-saves only the numbers.
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = CNN14()
    missing, unused = model.load_state_dict(weights, strict=False)
    if missing != ["window"] or unused:
        raise ValueError(f"weights don't fit: missing {missing}, unused {unused}")
    return model.eval()


def same_loudness(sounds):
    """Bring every clip to the same loudness, at a level typical of the training sounds."""
    return 0.05 * sounds / (sounds.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-12)
