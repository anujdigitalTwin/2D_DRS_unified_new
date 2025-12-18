#!/usr/bin/env python3
"""
Tracknetv3.py - End-to-end inference script (UPDATED to produce CSV compatible with LBW pipeline)

Usage:
    python Tracknetv3.py --video /path/to/video.mp4 --tracknet /path/to/TrackNet_best.pt \
        [--inpaint /path/to/InpaintNet_best.pt] [--output_dir results] [--output_video] [--device cpu]

Changes made for pipeline integration:
- CSV format now: frame,cx,cy,predicted  (pixel coordinates, frame index starting at 0)
- CSV is saved into args.output_dir AND into project_root/output/<video_basename>_ball.csv so
  other pipeline scripts can find it automatically without passing a path.
- Coordinates are strictly pixel coordinates in ORIGINAL frame space (no normalized values).
"""

import os
import cv2
import csv
import argparse
import numpy as np
import torch

# disable grad by default
torch.set_grad_enabled(False)

# Import user's model definitions (modelfinal.py must be present)
import utils.track_net_v3.modelfinal as models

# Model input resolution (common for TrackNet repos)
MODEL_W = 512
MODEL_H = 288

# Working detection resolution (user requested 1280x720)
DETECT_W = 1280
DETECT_H = 720

HEATMAP_VIS_TH = 0.01  # threshold for heatmap visibility

# ---------------------------
# Utils: video and frames
# ---------------------------
def read_video_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img.copy())
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    if len(frames) == 0:
        raise RuntimeError("No frames found in video.")
    return frames, fps

def write_video(frames, out_path, fps, size):
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for f in frames:
        vw.write(f)
    vw.release()

def resize_frames(frames, w, h):
    return [cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames]

# ---------------------------
# Sequence builders & utils
# ---------------------------
def build_seq_windows(frames, seq_len):
    """
    Returns list of tuples (seq_array, start_index)
    Each seq_array shape: (seq_len, H, W, 3)
    start_index = index of the first frame in original frames that corresponds to seq[0]
    """
    N = len(frames)
    windows = []
    if N == 0:
        return windows
    if N < seq_len:
        # pad with last frame
        seq = frames + [frames[-1]] * (seq_len - N)
        windows.append((np.stack(seq, axis=0), 0))
        return windows
    for start in range(0, N - seq_len + 1):
        seq = frames[start:start + seq_len]
        windows.append((np.stack(seq, axis=0), start))
    return windows

def heatmap_to_coord(hm):
    """
    hm: (H,W) or (C,H,W)
    returns (x, y, vis)
    """
    if hm.ndim == 3:
        hm_sum = hm.sum(axis=0)
    else:
        hm_sum = hm
    mx = float(hm_sum.max())
    if mx <= HEATMAP_VIS_TH:
        return 0, 0, 0
    idx = int(hm_sum.argmax())
    h, w = hm_sum.shape
    y = idx // w
    x = idx % w
    return int(x), int(y), 1

# ---------------------------
# Checkpoint introspection & model builders
# ---------------------------
def infer_shape_and_params_from_ckpt(ckpt):
    """
    Tries to infer in_ch, out_ch, seq_len, bg_mode from checkpoint structure.
    ckpt may be a dict with keys 'model' and 'param_dict', or a bare state_dict.
    """
    state = None
    param = {}
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state = ckpt['model']
        param = ckpt.get('param_dict', {}) or {}
    elif isinstance(ckpt, dict):
        # might be state_dict
        state = ckpt
    else:
        state = ckpt

    seq_len = int(param.get('seq_len', 8))
    bg_mode = param.get('bg_mode', '') or ''

    # attempt to find first conv weight to infer input channels
    in_ch = None
    out_ch = None
    if isinstance(state, dict):
        # find conv weights (4-dim tensors)
        convs = [(k, v) for k, v in state.items() if getattr(v, 'ndim', 0) == 4]
        if len(convs) > 0:
            # first conv weight commonly has shape (out, in, k, k)
            in_ch = convs[0][1].shape[1]
            out_ch = convs[-1][1].shape[0]
    if in_ch is None:
        in_ch = seq_len * 3 + (3 if 'concat' in bg_mode else 0)
    if out_ch is None:
        out_ch = seq_len if seq_len > 1 else 1
    return int(in_ch), int(out_ch), int(seq_len), bg_mode

def build_tracknet_from_checkpoint(tracknet_path, device):
    ckpt = torch.load(tracknet_path, map_location='cpu')
    in_ch, out_ch, seq_len, bg_mode = infer_shape_and_params_from_ckpt(ckpt)
    print(f"Constructing TrackNet(in_ch={in_ch}, out_ch={out_ch}), seq_len={seq_len}, bg_mode={bg_mode}")
    tracknet = models.TrackNet(in_ch, out_ch).to(device)
    # attempt to load
    try:
        if isinstance(ckpt, dict) and 'model' in ckpt:
            tracknet.load_state_dict(ckpt['model'])
        else:
            tracknet.load_state_dict(ckpt)
    except Exception:
        # non-strict load as fallback
        try:
            if isinstance(ckpt, dict) and 'model' in ckpt:
                tracknet.load_state_dict(ckpt['model'], strict=False)
            else:
                tracknet.load_state_dict(ckpt, strict=False)
            print("Warning: non-strict load used for TrackNet weights.")
        except Exception as e:
            print("Failed to load TrackNet checkpoint into model:", e)
            raise
    tracknet.eval()
    return tracknet, seq_len, bg_mode

def build_inpaint_from_checkpoint(inpaint_path, device):
    if not inpaint_path:
        return None, None
    ckpt = torch.load(inpaint_path, map_location='cpu',weights_only=False)
    # try to infer seq_len
    seq_len = 8
    if isinstance(ckpt, dict):
        pd = ckpt.get('param_dict', {}) or {}
        seq_len = pd.get('seq_len', seq_len)
    inpaint = models.InpaintNet().to(device)
    try:
        if isinstance(ckpt, dict) and 'model' in ckpt:
            inpaint.load_state_dict(ckpt['model'])
        else:
            inpaint.load_state_dict(ckpt)
    except Exception:
        try:
            if isinstance(ckpt, dict) and 'model' in ckpt:
                inpaint.load_state_dict(ckpt['model'], strict=False)
            else:
                inpaint.load_state_dict(ckpt, strict=False)
            print("Warning: non-strict load used for InpaintNet weights.")
        except Exception as e:
            print("Failed to load InpaintNet checkpoint:", e)
            raise
    inpaint.eval()
    return inpaint, int(seq_len)

# ---------------------------
# Inference: TrackNet (with BG concat)
# ---------------------------
def run_tracknet_inference(tracknet, frames_model, seq_len, bg_mode, device, batch_size=8):
    """
    frames_model: list of frames resized to MODEL_W x MODEL_H (BGR)
    Returns: pred dict with keys 'Frame', 'X', 'Y', 'Visibility' (frame indexes relative to frames_model)
    """
    windows = build_seq_windows(frames_model, seq_len)
    print(f"Number of sequences to run: {len(windows)} (seq_len={seq_len})")

    results = {'Frame': [], 'X': [], 'Y': [], 'Visibility': []}

    for bstart in range(0, len(windows), batch_size):
        batch = windows[bstart:bstart + batch_size]
        batch_arr = []
        start_indices = []
        for seq_arr, start_idx in batch:
            start_indices.append(start_idx)
            # seq_arr: (L, H, W, 3) BGR
            # convert to RGB for consistency (some models expect RGB)
            seq_rgb = seq_arr[..., ::-1]
            # channels: concatenate each frame's channels -> (L*3, H, W)
            chs = np.concatenate([np.moveaxis(img, -1, 0) for img in seq_rgb], axis=0)
            # if bg_mode requests concat, append bg frame channels (use FIRST seq frame as bg)
            if isinstance(bg_mode, str) and 'concat' in bg_mode:
                bg = seq_rgb[0]  # (H,W,3)
                bg_ch = np.moveaxis(bg, -1, 0)  # (3,H,W)
                chs = np.concatenate([chs, bg_ch], axis=0)
            chs = chs.astype(np.float32) / 255.0
            batch_arr.append(chs)
        x_in = torch.from_numpy(np.stack(batch_arr, axis=0)).float().to(device)  # (B, C, H, W)
        with torch.no_grad():
            y_out = tracknet(x_in).cpu().numpy()  # (B, out_ch, H, W) or similar

        for bi in range(y_out.shape[0]):
            out = y_out[bi]
            # If out channels == seq_len, pick last channel as final frame heatmap
            if out.shape[0] == seq_len:
                hm = out[-1]
            else:
                # else sum or take first channel
                hm = out.sum(axis=0)
            x, y, v = heatmap_to_coord(hm)
            # Map to frame index = start_idx + (seq_len - 1)
            frame_idx = start_indices[bi] + (seq_len - 1)
            results['Frame'].append(int(frame_idx))
            results['X'].append(int(x))
            results['Y'].append(int(y))
            results['Visibility'].append(int(v))
    return results

# ---------------------------
# InpaintNet post-processing
# ---------------------------
def run_inpaintnet(inpaintnet, pred_dict, seq_len_inpaint, device, img_size):
    """
    pred_dict contains 'Frame','X','Y','Visibility' for frames in increasing frame index order.
    img_size: (orig_w, orig_h) or (width,height) for denormalization if needed.
    This function normalizes coords to [0,1] based on img_size, builds sliding windows,
    runs inpaintnet and replaces Visibility==0 frames with inpainted coords where available.
    """
    if inpaintnet is None:
        return pred_dict

    N = len(pred_dict['Frame'])
    if N == 0:
        return pred_dict
    w_img, h_img = img_size
    # build arrays aligned by frame order (assume pred_dict['Frame'] increasing and corresponds 1:1 to frame indices)
    X = np.array(pred_dict['X'], dtype=np.float32)
    Y = np.array(pred_dict['Y'], dtype=np.float32)
    V = np.array(pred_dict['Visibility'], dtype=np.float32)

    # normalize coords to [0,1]
    norm_coor = np.stack([X / float(w_img), Y / float(h_img)], axis=1)  # (N,2)
    norm_coor = np.clip(norm_coor, 0.0, 1.0)
    mask = (V == 0).astype(np.float32).reshape(-1, 1)  # (N,1) 1 => missing

    # windows for inpainting: stride=1, last element corresponds to last frame in window
    windows = []
    idx_map = []
    if N < seq_len_inpaint:
        # single padded window
        seq_c = list(norm_coor) + [norm_coor[-1]] * (seq_len_inpaint - N)
        seq_m = list(mask) + [mask[-1]] * (seq_len_inpaint - N)
        windows.append((np.stack(seq_c, axis=0), np.stack(seq_m, axis=0)))
        idx_map.append((0, N))  # special mapping: will map the last element to N-1
    else:
        for s in range(0, N - seq_len_inpaint + 1):
            e = s + seq_len_inpaint
            windows.append((norm_coor[s:e], mask[s:e]))
            idx_map.append((s, e))

    # batch inference
    pred_sum = np.zeros((N, 2), dtype=np.float32)
    pred_count = np.zeros((N,), dtype=np.int32)
    batch_size = 16
    for i in range(0, len(windows), batch_size):
        batch = windows[i:i + batch_size]
        coords_batch = np.stack([b[0] for b in batch], axis=0)  # (B,L,2)
        mask_batch = np.stack([b[1] for b in batch], axis=0)    # (B,L,1)
        coords_t = torch.from_numpy(coords_batch).float().to(device)
        mask_t = torch.from_numpy(mask_batch).float().to(device)
        with torch.no_grad():
            # Expect inpaintnet(coords, mask) -> (B, L, 2) normalized coords
            out = inpaintnet(coords_t, mask_t).cpu().numpy()
        for bi, (s, e) in enumerate(idx_map[i:i + batch_size]):
            refined = out[bi]  # (L,2)
            # place refined last frame result into frame index e-1
            target_idx = e - 1
            if target_idx >= N:
                target_idx = N - 1
            pred_sum[target_idx] += refined[-1]
            pred_count[target_idx] += 1

    # Average ensemble predictions where available
    replaced = 0
    for idx in range(N):
        if pred_count[idx] > 0:
            refined = pred_sum[idx] / float(pred_count[idx])
            # Only replace if original visibility was 0
            if pred_dict['Visibility'][idx] == 0:
                new_x = int(np.clip(refined[0] * w_img, 0, w_img - 1))
                new_y = int(np.clip(refined[1] * h_img, 0, h_img - 1))
                pred_dict['X'][idx] = new_x
                pred_dict['Y'][idx] = new_y
                pred_dict['Visibility'][idx] = 1
                replaced += 1
    print(f"InpaintNet replaced {replaced} missing frames.")
    return pred_dict

# ---------------------------
# Output helpers (WRITTEN FOR THE LBW PIPELINE FORMAT)
# ---------------------------
def write_csv_for_lbw(pred_dict, out_csv):
    """
    Writes CSV in the format expected by lbwdetection / Drs_main:
      header: frame,cx,cy,predicted
      frame -> integer frame index starting at 0
      cx,cy -> pixel coordinates in ORIGINAL frame space (ints or floats)
      predicted -> 1 or 0 (visibility)
    """
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'cx', 'cy', 'predicted'])
        for i in range(len(pred_dict['Frame'])):
            fidx = int(pred_dict['Frame'][i])
            cx = pred_dict['X'][i]
            cy = pred_dict['Y'][i]
            pred = int(pred_dict['Visibility'][i])
            # Keep cx,cy as integers (pixel coordinates). LBW pipeline will accept floats too; int is safe.
            w.writerow([fidx, float(round(cx, 2)), float(round(cy, 2)), pred])
    print(f"Wrote LBW-style CSV: {out_csv}")

def draw_on_frames(frames, pred_dict, color=(0,0,255), radius=3):
    # frames: list of BGR frames (original resolution)
    for i, fidx in enumerate(pred_dict['Frame']):
        if 0 <= fidx < len(frames):
            if pred_dict['Visibility'][i]:
                x = int(pred_dict['X'][i])
                y = int(pred_dict['Y'][i])
                cv2.circle(frames[fidx], (x, y), radius, color, -1)
    return frames

# ---------------------------
# Main CLI
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True, help='input mp4 file')
    ap.add_argument('--tracknet', required=True, help='TrackNet checkpoint (best.pt)')
    ap.add_argument('--inpaint', default='', help='InpaintNet checkpoint (optional)')
    ap.add_argument('--output_dir', default='results', help='output directory (CSV + working files)')
    ap.add_argument('--output_video', action='store_true', help='save visualization video (with points)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='cpu or cuda')
    ap.add_argument('--batch_size', type=int, default=8, help='TrackNet batch size (sequences)')
    args = ap.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1) Read original frames and fps
    print("Reading video frames...")
    orig_frames, fps = read_video_frames(args.video)
    orig_h, orig_w = orig_frames[0].shape[:2]
    print(f"Original video size: {orig_w}x{orig_h}, {len(orig_frames)} frames, fps={fps}")

    # 2) Resize to detection size (1280x720) — mandatory as user requested
    print(f"Resizing frames to detection size: {DETECT_W}x{DETECT_H}")
    detect_frames = resize_frames(orig_frames, DETECT_W, DETECT_H)

    # Save working 720p video
    working_720p = os.path.join(args.output_dir, "working_720p.mp4")
    write_video(detect_frames, working_720p, fps, (DETECT_W, DETECT_H))
    print(f"Wrote 720p working video to {working_720p}")

    # 3) Resize to model input
    print(f"Resizing detection frames to model input: {MODEL_W}x{MODEL_H}")
    model_frames = resize_frames(detect_frames, MODEL_W, MODEL_H)

    # 4) Load models
    print("Loading TrackNet checkpoint...")
    tracknet, seq_len, bg_mode = build_tracknet_from_checkpoint(args.tracknet, device)

    inpaintnet = None
    seq_len_inpaint = seq_len
    if args.inpaint:
        print("Loading InpaintNet checkpoint...")
        inpaintnet, seq_len_inpaint = build_inpaint_from_checkpoint(args.inpaint, device)

    # 5) Run TrackNet inference on model-sized frames
    print("Running TrackNet inference...")
    raw_pred = run_tracknet_inference(tracknet, model_frames, seq_len, bg_mode, device, batch_size=args.batch_size)

    # 6) Scale coordinates from model size (MODEL_W x MODEL_H) -> ORIGINAL frame size (orig_w x orig_h)
    # Note: frames were resized: original -> detect (1280x720) -> model (512x288)
    # raw_pred coordinates are in model resolution (MODEL_W x MODEL_H). We scale directly to ORIGINAL size via two-step scale:
    # first scale model->detect, then detect->original
    sx_model_to_detect = DETECT_W / float(MODEL_W)
    sy_model_to_detect = DETECT_H / float(MODEL_H)
    sx_detect_to_orig = orig_w / float(DETECT_W)
    sy_detect_to_orig = orig_h / float(DETECT_H)
    sx = sx_model_to_detect * sx_detect_to_orig
    sy = sy_model_to_detect * sy_detect_to_orig

    scaled_pred = {'Frame': [], 'X': [], 'Y': [], 'Visibility': []}
    for i in range(len(raw_pred['Frame'])):
        frame_idx = int(raw_pred['Frame'][i])
        x_mod = raw_pred['X'][i]
        y_mod = raw_pred['Y'][i]
        v = int(raw_pred['Visibility'][i])
        # scale: model coords -> detect -> original
        x_orig = int(np.clip(round(x_mod * sx), 0, orig_w - 1))
        y_orig = int(np.clip(round(y_mod * sy), 0, orig_h - 1))
        scaled_pred['Frame'].append(frame_idx)   # 0-based frame index
        scaled_pred['X'].append(x_orig)
        scaled_pred['Y'].append(y_orig)
        scaled_pred['Visibility'].append(v)
    print(scaled_pred)
    # 7) Run InpaintNet (optional) on scaled coordinates (works in original pixel space)
    if inpaintnet is not None:
        print("Running InpaintNet to fill missing detections...")
        scaled_pred = run_inpaintnet(inpaintnet, scaled_pred, seq_len_inpaint, device, (orig_w, orig_h))

    # 8) Write CSV in LBW expected format and also auto-save to project output/
    base_name = os.path.splitext(os.path.basename(args.video))[0]
    out_csv = os.path.join(args.output_dir, f"{base_name}_ball.csv")
    # Primary write (to provided output_dir)
    write_csv_for_lbw(scaled_pred, out_csv)

    # Also auto-save to project root 'output/' so runDRSPipeline / LBWDetection finds it automatically
    # Project root computed relative to this script location:
    # this_dir = os.path.dirname(os.path.abspath(__file__))
    # project_root = os.path.dirname(this_dir)
    # proj_output_dir = os.path.join(project_root, "output")
    # os.makedirs(proj_output_dir, exist_ok=True)
    # auto_csv = os.path.join(proj_output_dir, f"{base_name}_ball.csv")
    # write_csv_for_lbw(scaled_pred, auto_csv)

    # 9) Optional visualization video (draw points onto ORIGINAL frames)
    if args.output_video:
        print("Producing visualization video with predictions drawn on original frames...")
        vis_frames = [f.copy() for f in orig_frames]
        vis_frames = draw_on_frames(vis_frames, scaled_pred, color=(0,0,255), radius=4)
        out_vid = os.path.join(args.output_dir, f"{base_name}_pred.mp4")
        write_video(vis_frames, out_vid, fps, (orig_w, orig_h))
        print(f"Wrote visualization video to {out_vid}")

    print("Done.")

if __name__ == "__main__":
    main()
