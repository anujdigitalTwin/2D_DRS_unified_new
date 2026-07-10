from utils.database import DatabaseManager

db = DatabaseManager()


def save_delivery_from_lbw(
    lbw,
    user,
    match,
    over=0,
    ball=1
):
    """
    Save one completed delivery from an LBWDetectionModel instance.
    """
    stump_size = getattr(lbw, "stump_size", {})

    pitch_point = getattr(lbw, "PITCH_POINT", None)
    impact_point = getattr(lbw, "IMPACT_POINT", None)
    hitting_stumps = getattr(lbw, "HITTING_STUMPS", None)
    ball_line_point = getattr(lbw, "BALL_LINE_POINT", None)

    ball_length = getattr(lbw, "ball_length", None)

    pitch_result = getattr(lbw, "PITCHING_RESULT", None)
    impact_result = getattr(lbw, "IMPACT_RESULT", None)
    hitting_result = getattr(lbw, "HITTING_RESULT", None)

    stump_image = getattr(lbw, "stump_img_path", None)

    delivery = {

        # "user": user,

        # "match": match,

        # "over": over,

        # "ball": ball,

        # "pitch_x": float(lbw.PITCH_POINT[0]) if lbw.PITCH_POINT is not None else 0.0,
        # "pitch_y": float(lbw.PITCH_POINT[1]) if lbw.PITCH_POINT is not None else 0.0,

        # "impact_x": float(lbw.IMPACT_POINT[0]) if lbw.IMPACT_POINT is not None else 0.0,
        # "impact_y": float(lbw.IMPACT_POINT[1]) if lbw.IMPACT_POINT is not None else 0.0,
        # # "impact_z": 0,

        # "stump_line": lbw.stump_size["ball_line"],

        # "ball_length": float(lbw.ball_length),

        # "stump_x": float(lbw.HITTING_STUMPS[0]),
        # "stump_y": float(lbw.HITTING_STUMPS[1]),
        # # "stump_z": 0,

        # "batting_stump": lbw.stump_size["batting_stump"],

        # "bowling_stump": lbw.stump_size["bowling_stump"],

        # "stump_image": lbw.stump_img_path,

        # "ball_overlay_x": float(lbw.BALL_LINE_POINT[0]),
        # "ball_overlay_y": float(lbw.BALL_LINE_POINT[1]),

        # "ball_line": lbw.stump_size["ball_line"],

        # # "speed": float(lbw.ball_speed),

        # "pitch_result": lbw.PITCHING_RESULT,

        # "impact_result": lbw.IMPACT_RESULT,

        # "hitting_result": lbw.HITTING_RESULT
       "user": user,

        "match": match,

        "over": over,

        "ball": ball,

        "pitch_x": float(pitch_point[0]) if pitch_point is not None else 0.0,
        "pitch_y": float(pitch_point[1]) if pitch_point is not None else 0.0,

        "impact_x": float(impact_point[0]) if impact_point is not None else 0.0,
        "impact_y": float(impact_point[1]) if impact_point is not None else 0.0,

        "stump_line": stump_size.get("ball_line"),

        "ball_length": float(ball_length) if ball_length is not None else 0.0,

        "stump_x": float(hitting_stumps[0]) if hitting_stumps is not None else 0.0,
        "stump_y": float(hitting_stumps[1]) if hitting_stumps is not None else 0.0,

        "batting_stump": stump_size.get("batting_stump"),

        "bowling_stump": stump_size.get("bowling_stump"),

        "stump_image": stump_image,

        "ball_overlay_x": float(ball_line_point[0]) if ball_line_point is not None else 0.0,
        "ball_overlay_y": float(ball_line_point[1]) if ball_line_point is not None else 0.0,

        "ball_line": stump_size.get("ball_line"),

        "batsman_side": getattr(lbw, "batsman_side", True),

        "pitch_result": pitch_result,

        "impact_result": impact_result,

        "hitting_result": hitting_result,
        
    }

    db.save_delivery(delivery)