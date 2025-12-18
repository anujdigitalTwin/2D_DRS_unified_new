import json
import os

def save_results_to_json(result_tuple, output_json_path="output.json", decision=0, review=0):
    """
    Save function return values into a structured JSON file.

    Parameters
    ----------
    result_tuple : tuple
        Expected order:
        (
            output_image_path,
            output_video_path,
            PITCH_FRAME,
            IMPACT_FRAME,
            HITTING_FRAME,
            FULL_TOSS_FLAG,
            seaming,
            PITCHING_RESULT,
            IMPACT_RESULT,
            HITTING_RESULT
        )
    output_json_path : str
        File path where the JSON will be saved.
    decision : int
        Image index or flag for the 'Decision' overlay.
    review : int
        Image index or flag for the 'Review' overlay.

    Returns
    -------
    str
        Path to the generated JSON file.
    """

    (
        output_image_path,
        output_video_path,
        PITCH_FRAME,
        IMPACT_FRAME,
        HITTING_FRAME,
        FULL_TOSS_FLAG,
        seaming,
        PITCHING_RESULT,
        IMPACT_RESULT,
        HITTING_RESULT
    ) = result_tuple

    # Build JSON structure
    data = {
        "video": os.path.basename(output_video_path),
        "overlays": [
            {"category": "Pitching", "image_index": PITCHING_RESULT, "start_frame": PITCH_FRAME},
            {"category": "Impact",   "image_index": IMPACT_RESULT, "start_frame": IMPACT_FRAME},
            {"category": "Hitting",  "image_index": HITTING_RESULT, "start_frame": HITTING_FRAME},
            {"category": "Decision", "image_index": decision, "start_frame": 0},
            {"category": "PlayerReview",   "image_index": review, "start_frame": 0} 
        ]   
    }

    # Write to JSON file
    with open(output_json_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"✅ JSON saved to: {output_json_path}")
    return output_json_path
