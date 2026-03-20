# """
# Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
# """

# import torch
# import torch.nn as nn
# import torchvision.transforms as T

# import numpy as np
# from PIL import Image, ImageDraw

# import sys
# import os
# import cv2  # Added for video processing

# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
# from engine.core import YAMLConfig


# def draw(images, labels, boxes, scores, thrh=0.4):
#     for i, im in enumerate(images):
#         draw = ImageDraw.Draw(im)

#         scr = scores[i]
#         lab = labels[i][scr > thrh]
#         box = boxes[i][scr > thrh]
#         scrs = scr[scr > thrh]

#         for j, b in enumerate(box):
#             draw.rectangle(list(b), outline='red')
#             draw.text((b[0], b[1]), text=f"{lab[j].item()} {round(scrs[j].item(), 2)}", fill='blue')

#         im.save('torch_results.jpg')


# def process_image(model, device, file_path):
#     im_pil = Image.open(file_path).convert('RGB')
#     w, h = im_pil.size
#     orig_size = torch.tensor([[w, h]]).to(device)

#     transforms = T.Compose([
#         T.Resize((640, 640)),
#         T.ToTensor(),
#     ])
#     im_data = transforms(im_pil).unsqueeze(0).to(device)

#     output = model(im_data, orig_size)
#     labels, boxes, scores = output

#     draw([im_pil], labels, boxes, scores)


# def process_video(model, device, file_path):
#     cap = cv2.VideoCapture(file_path)

#     # Get video properties
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter('torch_results.mp4', fourcc, fps, (orig_w, orig_h))

#     transforms = T.Compose([
#         T.Resize((640, 640)),
#         T.ToTensor(),
#     ])

#     # ------------------------- ADDED METRICS -------------------------
#     total_frames = 0
#     frames_with_detections = 0
#     total_detections = 0
#     thr = 0.4
#     # -----------------------------------------------------------------

#     print("Processing video frames...")
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break

#         total_frames += 1

#         frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

#         w, h = frame_pil.size
#         orig_size = torch.tensor([[w, h]]).to(device)

#         im_data = transforms(frame_pil).unsqueeze(0).to(device)

#         output = model(im_data, orig_size)
#         labels, boxes, scores = output

#         # ---------------------- COUNT DETECTIONS ----------------------
#         scr = scores[0]
#         valid = scr > thr
#         dets = valid.sum().item()

#         total_detections += dets
#         if dets > 0:
#             frames_with_detections += 1
#         # --------------------------------------------------------------

#         draw([frame_pil], labels, boxes, scores)

#         frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)

#         out.write(frame)
#         # after detections are computed per frame
#         if args.save_json:
#             results.append({
#                 "frame": frame_id,
#                 "detected": int(len(keep_boxes) > 0),
#                 "cx": float(cx) if len(keep_boxes) else 0.0,
#                 "cy": float(cy) if len(keep_boxes) else 0.0
#             })

#         if total_frames % 10 == 0:
#             print(f"Processed {total_frames} frames...")

#     cap.release()
#     out.release()

#     # ---------------------- PRINT SUMMARY -----------------------------
#     print("\n========== VIDEO DETECTION SUMMARY ==========")
#     print(f"Total frames: {total_frames}")
#     print(f"Frames with detections: {frames_with_detections}")
#     print(f"Frames without detections: {total_frames - frames_with_detections}")
#     print(f"Total detections in video: {total_detections}")
#     print(f"Average detections per frame: {total_detections / max(total_frames,1):.2f}")
#     print("==============================================\n")
#     # ------------------------------------------------------------------

#     print("Video processing complete. Result saved as 'torch_results.mp4'.")


# def main(args):
#     cfg = YAMLConfig(args.config, resume=args.resume)

#     if 'HGNetv2' in cfg.yaml_cfg:
#         cfg.yaml_cfg['HGNetv2']['pretrained'] = False

#     if args.resume:
#         checkpoint = torch.load(args.resume, map_location='cpu')
#         if 'ema' in checkpoint:
#             state = checkpoint['ema']['module']
#         else:
#             state = checkpoint['model']
#     else:
#         raise AttributeError('Only support resume to load model.state_dict by now.')

#     cfg.model.load_state_dict(state)

#     class Model(nn.Module):
#         def __init__(self):
#             super().__init__()
#             self.model = cfg.model.deploy()
#             self.postprocessor = cfg.postprocessor.deploy()

#         def forward(self, images, orig_target_sizes):
#             outputs = self.model(images)
#             outputs = self.postprocessor(outputs, orig_target_sizes)
#             return outputs

#     device = args.device
#     model = Model().to(device)

#     file_path = args.input
#     if os.path.splitext(file_path)[-1].lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
#         process_image(model, device, file_path)
#         print("Image processing complete.")
#     else:
#         results = []  # <-- FIX: initialize here

#         process_video(model, device, file_path)
#         if args.save_json:
#             with open("torch_results.json", "w") as f:
#                 json.dump(results, f)


# if __name__ == '__main__':
#     import argparse
#     parser = argparse.ArgumentParser()
#     parser.add_argument('-c', '--config', type=str, required=True)
#     parser.add_argument('-r', '--resume', type=str, required=True)
#     parser.add_argument('-i', '--input', type=str, required=True)
#     parser.add_argument('-d', '--device', type=str, default='cpu')
#     parser.add_argument("--save-json", action="store_true")
#     args = parser.parse_args()
#     main(args)


"""
Copyright (c) 2024 The D-FINE Authors.
RT-DETRv4 Video & Image Inference (Fixed + Extended)
"""

import os
import sys
import json
from pathlib import Path
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
import numpy as np
from PIL import Image, ImageDraw

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from engine.core import YAMLConfig


DEFAULT_IMAGE_OUTPUT = "torch_results.jpg"
DEFAULT_VIDEO_OUTPUT = "torch_results.mp4"
DEFAULT_JSON_OUTPUT = "torch_results.json"


def ensure_parent_dir(file_path):
    parent = Path(file_path).expanduser().resolve().parent
    parent.mkdir(parents=True, exist_ok=True)


# ---------------------- DRAW UTIL ----------------------
def draw_boxes(image, labels, boxes, scores, thr=0.4):
    draw = ImageDraw.Draw(image)

    for lbl, box, score in zip(labels, boxes, scores):
        if score < thr:
            continue
        draw.rectangle(list(box), outline='red', width=2)
        draw.text(
            (box[0], box[1]),
            f"{int(lbl)} {score:.2f}",
            fill='blue'
        )


# ---------------------- IMAGE ----------------------
def process_image(model, device, image_path, output_image_path=DEFAULT_IMAGE_OUTPUT):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    orig_size = torch.tensor([[w, h]], device=device)

    transform = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor()
    ])

    inp = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        labels, boxes, scores = model(inp, orig_size)

    # Move outputs to CPU and convert to python lists to avoid keeping GPU tensors
    lbls = labels[0].detach().cpu().tolist() if isinstance(labels[0], torch.Tensor) else list(labels[0])
    bxs = boxes[0].detach().cpu().tolist() if isinstance(boxes[0], torch.Tensor) else list(boxes[0])
    scrs = scores[0].detach().cpu().tolist() if isinstance(scores[0], torch.Tensor) else list(scores[0])

    draw_boxes(image, lbls, bxs, scrs)

    ensure_parent_dir(output_image_path)
    image.save(output_image_path)
    print(f"Image saved as {output_image_path}")


# ---------------------- VIDEO ----------------------
def process_video(
    model,
    device,
    video_path,
    save_json=False,
    output_video_path=DEFAULT_VIDEO_OUTPUT,
    output_json_path=DEFAULT_JSON_OUTPUT,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        fps = 25.0
    if fps > 60.0:
        print(f"High source FPS detected ({fps:.3f}); using 60.0 FPS for output writer.")
        fps = 60.0

    ensure_parent_dir(output_video_path)
    out = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H)
    )
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to create output video: {output_video_path}")

    transform = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor()
    ])

    results = []
    frame_id = 0
    thr = 0.4

    total_frames = 0
    frames_with_det = 0
    total_dets = 0

    print("Processing video frames...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        frame_id += 1

        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        w, h = pil.size
        orig_size = torch.tensor([[w, h]], device=device)

        inp = transform(pil).unsqueeze(0).to(device)
        with torch.inference_mode():
            labels, boxes, scores = model(inp, orig_size)

        # Move tensors to CPU and convert to python lists to prevent accumulating GPU graph
        lbls = labels[0].detach().cpu().tolist() if isinstance(labels[0], torch.Tensor) else list(labels[0])
        bxs = boxes[0].detach().cpu().tolist() if isinstance(boxes[0], torch.Tensor) else list(boxes[0])
        scrs = scores[0].detach().cpu().tolist() if isinstance(scores[0], torch.Tensor) else list(scores[0])

        # compute detections using cpu lists
        scr = scrs
        keep = [s > thr for s in scr]
        dets = int(sum(1 for k in keep if k))

        total_dets += dets
        if dets > 0:
            frames_with_det += 1

        if save_json:
            if dets > 0:
                # find first kept box
                for idx, k in enumerate(keep):
                    if k:
                        b = bxs[idx]
                        break
                cx = float((b[0] + b[2]) / 2)
                cy = float((b[1] + b[3]) / 2)
                detected = 1
            else:
                cx, cy, detected = 0.0, 0.0, 0

            results.append({
                "frame": frame_id,
                "detected": detected,
                "cx": cx,
                "cy": cy
            })

        draw_boxes(pil, lbls, bxs, scrs)
        out.write(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))

        if frame_id % 10 == 0:
            print(f"Processed {frame_id} frames...")

        # free intermediate GPU memory every few frames
        del inp
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    cap.release()
    out.release()

    print("\n========== VIDEO DETECTION SUMMARY ==========")
    print(f"Total frames: {total_frames}")
    print(f"Frames with detections: {frames_with_det}")
    print(f"Frames without detections: {total_frames - frames_with_det}")
    print(f"Total detections: {total_dets}")
    print(f"Avg dets/frame: {total_dets / max(total_frames,1):.2f}")
    print("============================================\n")

    print(f"Video saved as {output_video_path}")

    if save_json:
        ensure_parent_dir(output_json_path)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"JSON saved as {output_json_path}")


# ---------------------- MAIN ----------------------
def main(args):
    cfg = YAMLConfig(args.config, resume=args.resume)

    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False

    checkpoint = torch.load(args.resume, map_location="cpu")
    state = checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_sizes):
            out = self.model(images)
            return self.post(out, orig_sizes)

    device = torch.device(args.device)
    model = Model().to(device).eval()

    ext = os.path.splitext(args.input)[-1].lower()
    if ext in [".jpg", ".png", ".jpeg", ".bmp"]:
        process_image(model, device, args.input, args.output_image)
    else:
        process_video(
            model,
            device,
            args.input,
            args.save_json,
            args.output_video,
            args.output_json,
        )


# ---------------------- CLI ----------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-r", "--resume", required=True)
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-d", "--device", default="cpu")
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--output-image", default=DEFAULT_IMAGE_OUTPUT)
    parser.add_argument("--output-video", default=DEFAULT_VIDEO_OUTPUT)
    parser.add_argument("--output-json", default=DEFAULT_JSON_OUTPUT)
    args = parser.parse_args()

    main(args)
