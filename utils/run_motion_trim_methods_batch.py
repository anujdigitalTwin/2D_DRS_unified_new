import argparse
import json
import os
import traceback
from datetime import datetime
from typing import Dict, List

from motion_trim_method_1 import process_folder as run_method_1
from motion_trim_method_2 import process_folder as run_method_2


def list_target_folders(output_root: str, prefix: str) -> List[str]:
    if not os.path.isdir(output_root):
        return []
    names = sorted(os.listdir(output_root))
    folders = []
    for name in names:
        path = os.path.join(output_root, name)
        if os.path.isdir(path) and name.startswith(prefix):
            folders.append(path)
    return folders


def run_for_folder(input_folder: str, save_root: str) -> Dict:
    folder_name = os.path.basename(os.path.normpath(input_folder))
    out_dir = os.path.join(save_root, folder_name)
    os.makedirs(out_dir, exist_ok=True)

    result: Dict = {
        "folder": input_folder,
        "output": out_dir,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "method_1": None,
        "method_2": None,
        "errors": [],
    }

    try:
        result["method_1"] = run_method_1(input_folder, save_root)
    except Exception as exc:
        result["errors"].append({"method": "method_1", "error": str(exc), "trace": traceback.format_exc()})

    try:
        result["method_2"] = run_method_2(input_folder, save_root)
    except Exception as exc:
        result["errors"].append({"method": "method_2", "error": str(exc), "trace": traceback.format_exc()})

    summary_path = os.path.join(out_dir, f"batch_summary_{folder_name}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser("Run motion trim methods over output/* folders")
    parser.add_argument(
        "--input-root",
        default="/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output",
        help="Root folder containing 202603* run folders",
    )
    parser.add_argument(
        "--prefix",
        default="202603",
        help="Process only folders with this prefix",
    )
    parser.add_argument(
        "--save-root",
        default="/home/ubuntu/motion_trim_method1_method2_results",
        help="Where method outputs are written",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If >0, process only first N matching folders",
    )
    args = parser.parse_args()

    os.makedirs(args.save_root, exist_ok=True)
    folders = list_target_folders(args.input_root, args.prefix)

    if args.limit > 0:
        folders = folders[: args.limit]

    if not folders:
        print("No folders found for prefix:", args.prefix)
        return

    all_results = []
    for folder in folders:
        print(f"\n=== Processing: {folder} ===")
        result = run_for_folder(folder, args.save_root)
        all_results.append(result)

    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    overall_path = os.path.join(args.save_root, f"batch_results_{args.prefix}_{stamp}.json")
    with open(overall_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\nCompleted.")
    print("Summary:", overall_path)


if __name__ == "__main__":
    main()
