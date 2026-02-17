import torch


def extract_hf_fft(x, cutoff_ratio=0.15):
    """Extract high-frequency component using FFT high-pass mask."""
    if x.dim() != 4:
        raise ValueError(f'Expected BCHW tensor, got shape {tuple(x.shape)}')
    cutoff_ratio = float(max(0.0, min(1.0, cutoff_ratio)))

    b, c, h, w = x.shape
    fft = torch.fft.fft2(x, dim=(-2, -1))
    fft = torch.fft.fftshift(fft, dim=(-2, -1))

    yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w)
    rr = torch.sqrt(xx * xx + yy * yy)
    high_mask = (rr >= cutoff_ratio).to(x.dtype)

    fft_high = fft * high_mask
    fft_high = torch.fft.ifftshift(fft_high, dim=(-2, -1))
    hf = torch.fft.ifft2(fft_high, dim=(-2, -1)).real
    return hf
