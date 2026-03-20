import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_INPUT_ROOTS = [
    "/home/ubuntu/clips/tracknetv4_4k_inference results",
    "/home/ubuntu/clips/1080p/tracknetv4_inference results",
    "/home/ubuntu/clips/1440p/tracknetv4_inference results",
]
DEFAULT_SCAN_BASE = "/home/ubuntu/clips"
DEFAULT_PLOTS_DIR = "/home/ubuntu/clips/plots"


def normalize_columns(fieldnames: list[str]) -> dict[str, str]:
    normalized = {name.strip().lower(): name for name in fieldnames if name}
    return normalized


def build_cxcy_name(source_csv: Path) -> str:
    stem = source_csv.stem
    if stem.endswith("_predict"):
        stem = stem[: -len("_predict")]
    return f"{stem}_cxcy.csv"


def parse_predict_csv(csv_path: Path):
    frames = []
    cxs = []
    cys = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV is missing header")

        col_map = normalize_columns(reader.fieldnames)
        frame_col = col_map.get("frame")
        x_col = col_map.get("x") or col_map.get("cx")
        y_col = col_map.get("y") or col_map.get("cy")

        if not frame_col or not x_col or not y_col:
            raise ValueError(f"Required columns not found in {csv_path.name}; found: {reader.fieldnames}")

        for row in reader:
            try:
                frame = int(float(row[frame_col]))
                cx = int(float(row[x_col]))
                cy = int(float(row[y_col]))
            except (TypeError, ValueError):
                continue

            frames.append(frame)
            cxs.append(cx)
            cys.append(cy)

    if not frames:
        raise ValueError("No valid rows found")

    return frames, cxs, cys


def parse_detection_json(json_path: Path):
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("JSON is not a list")

    frames = []
    cxs = []
    cys = []

    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            frame = int(float(item.get("frame")))
            cx = int(float(item.get("cx", item.get("x"))))
            cy = int(float(item.get("cy", item.get("y"))))
        except (TypeError, ValueError):
            continue

        # Optional detected flag in RT-DETR json
        detected = item.get("detected")
        if detected is not None and not bool(detected):
            continue

        frames.append(frame)
        cxs.append(cx)
        cys.append(cy)

    if not frames:
        raise ValueError("No valid rows found in json")
    return frames, cxs, cys


def parse_points(path: Path):
    if path.suffix.lower() == ".json":
        return parse_detection_json(path)
    return parse_predict_csv(path)


def write_cxcy_csv(output_path: Path, frames: list[int], cxs: list[int], cys: list[int]):
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "cx", "cy"])
        for frame, cx, cy in zip(frames, cxs, cys):
            writer.writerow([frame, cx, cy])


def _sort_key(csv_path: Path) -> tuple:
    """Sort by numeric suffix in stem so 1_predict < 2_predict < 10_predict."""
    match = re.search(r'(\d+)', csv_path.stem)
    return (int(match.group(1)) if match else float('inf'), csv_path.stem)


def _root_label(root: Path) -> str:
    """Build model+resolution label e.g. tracknetv4_4k_inference_results."""
    clean_name = root.name.replace(" ", "_").lower()
    parent = root.parent.name.lower()

    # Model prefix from root folder name
    model_match = re.match(r"([a-z0-9\-]+)", clean_name)
    model = model_match.group(1) if model_match else "model"

    # Resolution from parent folder like 1080p/720p/512p, else infer 4k from root name
    res_match = re.match(r"^(\d{3,4}p)$", parent)
    if res_match:
        resolution = res_match.group(1)
    elif "4k" in clean_name:
        resolution = "4k"
    else:
        resolution = "native"

    # Remaining suffix: inference_results / results / etc.
    suffix = clean_name
    if suffix.startswith(f"{model}_"):
        suffix = suffix[len(model) + 1 :]

    if suffix.startswith(f"{resolution}_"):
        suffix = suffix[len(resolution) + 1 :]
    elif suffix == resolution:
        suffix = ""

    return f"{model}_{resolution}_{suffix}".strip("_")


def generate_cxcy_csv(csv_path: Path) -> Path:
    frames, cxs, cys = parse_points(csv_path)
    cxcy_csv_path = csv_path.parent / build_cxcy_name(csv_path)
    write_cxcy_csv(cxcy_csv_path, frames, cxs, cys)
    return cxcy_csv_path


def save_scatter_plot(csv_path: Path, plots_dir: Path) -> Path:
    """Create one scatter PNG for a single predict CSV."""
    frames, cxs, cys = parse_points(csv_path)
    # Filter rows where ball is not visible (cx == 0 and cy == 0)
    filtered = [(f, cy) for f, cx, cy in zip(frames, cxs, cys) if not (cx == 0 and cy == 0)]
    if filtered:
        f_vals, cy_vals = zip(*filtered)
    else:
        f_vals, cy_vals = [], []

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(f_vals, cy_vals, s=10)
    ax.invert_yaxis()
    ax.set_title(csv_path.name, fontsize=9)
    ax.set_xlabel("frame", fontsize=8)
    ax.set_ylabel("cy", fontsize=8)

    plt.tight_layout(pad=3.0)
    out_path = plots_dir / f"{csv_path.stem}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_subplots_for_root(root: Path, plots_dir: Path, csv_paths: list[Path]) -> Path | None:
    """Create one scatter-subplot PNG for all predict CSVs in one model/res root."""
    csv_paths = sorted(csv_paths, key=_sort_key)
    if not csv_paths:
        return None

    num_files = len(csv_paths)
    cols = math.ceil(math.sqrt(num_files))
    rows = math.ceil(num_files / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    axes = axes.flatten() if num_files > 1 else [axes]

    for i, csv_path in enumerate(csv_paths):
        ax = axes[i]
        try:
            frames, cxs, cys = parse_points(csv_path)
            filtered = [(f, cy) for f, cx, cy in zip(frames, cxs, cys) if not (cx == 0 and cy == 0)]
            if filtered:
                f_vals, cy_vals = zip(*filtered)
            else:
                f_vals, cy_vals = [], []

            ax.scatter(f_vals, cy_vals, s=10)
            ax.invert_yaxis()
            ax.set_title(csv_path.name, fontsize=9)
            ax.set_xlabel("frame", fontsize=8)
            ax.set_ylabel("cy", fontsize=8)
        except Exception as exc:
            ax.axis("off")
            ax.set_title(f"{csv_path.name}\\nERR: {exc}", fontsize=7)

    for j in range(len(csv_paths), len(axes)):
        axes[j].axis("off")

    plt.tight_layout(pad=3.0)
    plt.subplots_adjust(wspace=0.4, hspace=0.5)

    out_path = plots_dir / f"scatter_subplots_{_root_label(root)}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def discover_predict_roots(scan_base: Path) -> list[Path]:
    roots = []
    for d in scan_base.rglob("*"):
        if not d.is_dir():
            continue
        has_supported = False
        for pattern in ("*_predict.csv", "*_tracknetv2.csv", "*_rtdetr.csv", "*_rt_detr.json", "*_tracknetv2.json"):
            if any(d.rglob(pattern)):
                has_supported = True
                break
        if has_supported:
            roots.append(d)

    dedup = []
    roots = sorted(set(roots), key=lambda p: str(p))
    for candidate in roots:
        # Keep highest-level root that contains predict CSVs, avoid per-video subfolders.
        if any(str(candidate).startswith(str(existing) + "/") for existing in dedup):
            continue
        dedup.append(candidate)
    return dedup


def collect_predict_csvs(input_roots: list[Path]) -> dict[Path, list[Path]]:
    result = {}
    for root in input_roots:
        if not root.exists():
            print(f"Skipping missing root: {root}")
            continue
        csv_paths = set()
        for pattern in ("*_predict.csv", "*_tracknetv2.csv", "*_rtdetr.csv", "*_rt_detr.json", "*_tracknetv2.json"):
            for file_path in root.rglob(pattern):
                csv_paths.add(file_path)
        result[root] = sorted(csv_paths)
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate cx/cy CSVs and frame-vs-cy plots from TrackNetV4 predict CSV files."
    )
    parser.add_argument(
        "--input_roots",
        nargs="+",
        default=None,
        help="One or more roots to scan recursively for *_predict.csv files.",
    )
    parser.add_argument(
        "--scan_base",
        default=DEFAULT_SCAN_BASE,
        help="When --input_roots is omitted, auto-discover roots under this directory.",
    )
    parser.add_argument(
        "--plots_dir",
        default=DEFAULT_PLOTS_DIR,
        help="Output folder where all plot PNG files are written.",
    )
    parser.add_argument(
        "--write_individual",
        action="store_true",
        help="Also write one scatter PNG per source file.",
    )
    parser.add_argument(
        "--write_cxcy",
        action="store_true",
        help="Also write *_cxcy.csv beside each source file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.input_roots:
        input_roots = [Path(path) for path in args.input_roots]
    else:
        discovered = discover_predict_roots(Path(args.scan_base))
        input_roots = discovered if discovered else [Path(path) for path in DEFAULT_INPUT_ROOTS]

    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    csvs_by_root = collect_predict_csvs(input_roots)
    total = sum(len(v) for v in csvs_by_root.values())
    if total == 0:
        print("No *_predict.csv files found in provided roots.")
        return

    print(f"Found {total} source file(s) across {len(csvs_by_root)} root(s).")

    # Optional: generate _cxcy.csv beside each source
    if args.write_cxcy:
        cxcy_ok, cxcy_err = 0, 0
        for root, csv_paths in csvs_by_root.items():
            for csv_path in csv_paths:
                try:
                    cxcy_path = generate_cxcy_csv(csv_path)
                    cxcy_ok += 1
                    print(f"  cxcy OK  {cxcy_path}")
                except Exception as exc:
                    cxcy_err += 1
                    print(f"  cxcy ERR {csv_path} :: {exc}")
        print(f"\ncxcy CSVs: success={cxcy_ok}, failed={cxcy_err}")

    # Optional: one scatter PNG per source
    if args.write_individual:
        plot_ok, plot_err = 0, 0
        all_csvs = [csv for csv_list in csvs_by_root.values() for csv in csv_list]
        for csv_path in all_csvs:
            try:
                out_path = save_scatter_plot(csv_path, plots_dir)
                plot_ok += 1
                print(f"  plot OK  {out_path}")
            except Exception as exc:
                plot_err += 1
                print(f"  plot ERR {csv_path} :: {exc}")
        print(f"\nPlots: success={plot_ok}, failed={plot_err}")

    # ── Step 3: grouped subplot plot per model+resolution root ──────────────
    subplot_ok, subplot_err = 0, 0
    for root, csv_paths in csvs_by_root.items():
        try:
            out_path = save_subplots_for_root(root, plots_dir, csv_paths)
            if out_path:
                subplot_ok += 1
                print(f"  subplot OK  {out_path}")
        except Exception as exc:
            subplot_err += 1
            print(f"  subplot ERR {root} :: {exc}")

    print(f"\nSubplots: success={subplot_ok}, failed={subplot_err}")

    print(f"\nAll done. Plots saved to: {plots_dir}")


if __name__ == "__main__":
    main()