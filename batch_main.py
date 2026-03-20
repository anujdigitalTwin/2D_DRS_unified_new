"""
Batch DRS Pipeline Script
Processes all MP4 videos in a replays directory using the DRS pipeline
"""

import os
import sys
import glob
import json
from pathlib import Path
from utils.runDRSPipeline import run_drs_pipeline

# Configuration
REPLAYS_DIR = "/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/test_outputs/20260301_bc6ad9fb-9103-4350-b123-d6f9e7c50b5a/replays"
STUMP_IMG_PATH = "/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/test_outputs/stump_input.png"
OUTPUT_SUMMARY_PATH = "/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/batch_results_summary.json"

def process_videos():
    """Process all MP4 videos in the replays directory"""
    
    # Validate input paths
    if not os.path.exists(REPLAYS_DIR):
        print(f"❌ Replays directory not found: {REPLAYS_DIR}")
        return False
    
    if not os.path.exists(STUMP_IMG_PATH):
        print(f"❌ Stump image not found: {STUMP_IMG_PATH}")
        return False
    
    # Find all MP4 files
    video_files = sorted(glob.glob(os.path.join(REPLAYS_DIR, "*.mp4")))
    
    if not video_files:
        print(f"❌ No MP4 files found in {REPLAYS_DIR}")
        return False
    
    print(f"\n{'='*80}")
    print(f"🎬 BATCH DRS PIPELINE")
    print(f"{'='*80}")
    print(f"📁 Input directory: {REPLAYS_DIR}")
    print(f"🖼️  Stump image: {STUMP_IMG_PATH}")
    print(f"📊 Total videos to process: {len(video_files)}")
    print(f"{'='*80}\n")
    
    results = {
        "total_videos": len(video_files),
        "processed": 0,
        "successful": 0,
        "failed": 0,
        "videos": []
    }
    
    for idx, video_path in enumerate(video_files, 1):
        video_name = os.path.basename(video_path)
        print(f"\n[{idx}/{len(video_files)}] Processing: {video_name}")
        print(f"{'─'*80}")
        
        try:
            # Run DRS pipeline
            output_video_path = run_drs_pipeline(
                input_video_path=video_path,
                stump_img_path=STUMP_IMG_PATH,
                batsman_side=True,
                umpiresCall=0,
            )
            
            results["processed"] += 1
            
            if output_video_path and output_video_path[0] is not None:
                print(f"✅ SUCCESS: {video_name}")
                print(f"   Output: {output_video_path[0]}")
                results["successful"] += 1
                results["videos"].append({
                    "input": video_path,
                    "output": output_video_path[0],
                    "status": "success"
                })
            else:
                print(f"⚠️  FAILED: {video_name} - No output generated")
                results["failed"] += 1
                results["videos"].append({
                    "input": video_path,
                    "output": None,
                    "status": "failed"
                })
        
        except Exception as e:
            print(f"❌ ERROR: {video_name}")
            print(f"   Exception: {str(e)}")
            results["failed"] += 1
            results["videos"].append({
                "input": video_path,
                "output": None,
                "status": "error",
                "error": str(e)
            })
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"📊 BATCH PROCESSING SUMMARY")
    print(f"{'='*80}")
    print(f"Total videos processed: {results['processed']}")
    print(f"✅ Successful: {results['successful']}")
    print(f"❌ Failed: {results['failed']}")
    print(f"Success rate: {(results['successful']/results['processed']*100):.1f}%" if results['processed'] > 0 else "N/A")
    print(f"{'='*80}\n")
    
    # Save results summary
    try:
        with open(OUTPUT_SUMMARY_PATH, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"💾 Results saved to: {OUTPUT_SUMMARY_PATH}\n")
    except Exception as e:
        print(f"⚠️  Could not save results summary: {str(e)}\n")
    
    return results["failed"] == 0

if __name__ == "__main__":
    try:
        success = process_videos()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️  Batch processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        sys.exit(1)
