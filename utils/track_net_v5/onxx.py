import torch

from utils.track_net_v5.models_factory.builder import build_model

# Build architecture
model = build_model(dict(
    type='TrackNetV5',
    backbone=dict(
        type='TrackNetV2Backbone',
        in_channels=13
    ),
    neck=dict(type='TrackNetV2Neck'),
    head=dict(
        type='R_STRHead',
        in_channels=64,
        out_channels=3
    )
))

# Load checkpoint
ckpt = torch.load(
    "AI_models/TrackNetV5.pth",
    map_location="cpu"
)

state_dict = ckpt.get("model_state_dict", ckpt)

# Remove DataParallel prefix
new_state_dict = {}

for k, v in state_dict.items():
    if k.startswith("module."):
        k = k[7:]
    new_state_dict[k] = v

# Load weights
model.load_state_dict(new_state_dict)

model.eval()

print("✅ Model loaded")

# Export ONNX
torch.onnx.export(
    model,
    torch.randn(1, 9, 288, 512),
    "TrackNetV5.onnx",
    opset_version=18
)

print("✅ Exported TrackNetV5.onnx")