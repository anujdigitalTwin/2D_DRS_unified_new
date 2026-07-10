# import json
# import os
# from datetime import datetime


# import os
# import json

# import os
# import json


# class DeliveryHistory:

#     def __init__(self):

#         project_root = os.path.dirname(
#             os.path.dirname(os.path.abspath(__file__))
#         )

#         output_dir = os.path.join(
#             project_root,
#             "output"
#         )

#         os.makedirs(output_dir, exist_ok=True)

#         self.history_file = os.path.join(
#             output_dir,
#             "delivery_history.json"
#         )

#         if not os.path.exists(self.history_file):

#             with open(self.history_file, "w") as f:

#                 json.dump([], f, indent=4)
#     # -------------------------------------------------------
#     # Save one delivery
#     # -------------------------------------------------------
#     def add_delivery(
#         self,
#         pitch_point,
#         ball_line_point,
#         pitch_length,
#         pitch_zone,
#         batting_stump,
#         bowling_stump,
#         stump_image,
#         ball_line=None,
#         speed=None,
#         pitch_frame=None,
#         impact_frame=None,
#         extra=None
#     ):

#         # Read history
#         with open(self.history_file, "r") as f:
#             history = json.load(f)

#         delivery = {

#             # Delivery Number
#             "delivery_no": len(history) + 1,

#             # Time
#             "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

#             # -----------------------------
#             # Pitch Information
#             # -----------------------------
#             "pitch_point": [
#                 float(pitch_point[0]),
#                 float(pitch_point[1])
#             ],

#             "pitch_length": float(pitch_length),

#             "pitch_zone": pitch_zone,

#             # -----------------------------
#             # Stump Information
#             # -----------------------------
#             "ball_line_point": [
#                 float(ball_line_point[0]),
#                 float(ball_line_point[1])
#             ],

#             "ball_line": ball_line,

#             "batting_stump": list(map(float, batting_stump)),

#             "bowling_stump": list(map(float, bowling_stump)),

#             "stump_image": stump_image,

#             # -----------------------------
#             # Ball Information
#             # -----------------------------
#             "speed": speed,

#             "pitch_frame": pitch_frame,

#             "impact_frame": impact_frame,

#             # -----------------------------
#             # Extra Information
#             # -----------------------------
#             "extra": extra
#         }

#         history.append(delivery)

#         with open(self.history_file, "w") as f:
#             json.dump(history, f, indent=4)

#     # -------------------------------------------------------
#     # Get all deliveries
#     # -------------------------------------------------------
#     def get_all(self):

#         with open(self.history_file, "r") as f:
#             return json.load(f)

#     # -------------------------------------------------------
#     # Get last N deliveries
#     # -------------------------------------------------------
#     def get_last(self, n=5):

#         history = self.get_all()

#         return history[-n:]

#     # -------------------------------------------------------
#     # Get one delivery
#     # -------------------------------------------------------
#     def get_delivery(self, delivery_no):

#         history = self.get_all()

#         for delivery in history:
#             if delivery["delivery_no"] == delivery_no:
#                 return delivery

#         return None

#     # -------------------------------------------------------
#     # Clear history
#     # -------------------------------------------------------
#     def clear(self):

#         with open(self.history_file, "w") as f:
#             json.dump([], f, indent=4)