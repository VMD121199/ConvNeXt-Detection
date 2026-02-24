import torch
import torch.nn as nn
from models.convnext.model import ConvNext

torch.backends.mkldnn.enabled = False
torch.backends.mkldnn.enabled = False

def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

@torch.no_grad()
def print_feature_shapes(feats, name="feats"):
    assert isinstance(feats, (list, tuple)) and len(feats) > 0
    print(f"{name}:")
    for i, f in enumerate(feats):
        print(f"  [{i}] shape={tuple(f.shape)} dtype={f.dtype} device={f.device}")

def main():
    torch.manual_seed(0)

    model = ConvNext(
        in_chans=3,
        depths=[2, 2, 6, 2],
        dims=[96, 192, 384, 768],
        mlp_ratio=4.0,
        layer_scale_init=1e-6,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).train()

    B, C, H, W = 2, 3, 640, 640
    x = torch.randn(B, C, H, W, device=device)

    print("Device:", device)
    print("Params:", count_params(model))

    feats = model.forward_features(x)
    print_feature_shapes(feats, "forward FP32")

    # Expected: c2: H/8, c3: H/16, c4: H/32
    assert feats[0].shape[-2:] == (H // 8,  W // 8),  f"c2 spatial mismatch: {feats[0].shape[-2:]}"
    assert feats[1].shape[-2:] == (H // 16, W // 16), f"c3 spatial mismatch: {feats[1].shape[-2:]}"
    assert feats[2].shape[-2:] == (H // 32, W // 32), f"c4 spatial mismatch: {feats[2].shape[-2:]}"

    # ---- Backward sanity ----
    loss = sum(f.mean() for f in feats)
    loss.backward()

    # Check that gradients exist and are finite for a few params
    bad = 0
    checked = 0
    for n, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            checked += 1
            if not torch.isfinite(p.grad).all():
                bad += 1
                print("Non-finite grad in:", n)
            if checked >= 10:
                break
    print(f"Grad check: checked={checked}, non_finite={bad}")
    assert bad == 0, "Found non-finite gradients."

    # ---- Optional AMP sanity ----
    if device == "cuda":
        scaler = torch.cuda.amp.GradScaler()
        model.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            feats_amp = model(x)
            loss_amp = sum(f.mean() for f in feats_amp)
        scaler.scale(loss_amp).backward()
        scaler.step(torch.optim.SGD(model.parameters(), lr=1e-3))
        scaler.update()
        print_feature_shapes(feats_amp, "forward AMP")

    print("OK: backbone forward/backward works.")

if __name__ == "__main__":
    main()