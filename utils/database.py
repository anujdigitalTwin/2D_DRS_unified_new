import json
import psycopg2


class DatabaseManager:

    def __init__(self):

        self.conn = psycopg2.connect(
            host="localhost",
            database="EdgePlayTrackingDB",
            user="postgres",
            password="admin",
            port=5432
        )

        self.conn.autocommit = True
        self.cursor = self.conn.cursor()

        print("✅ PostgreSQL Connected")

    ######################################################
    # USER
    ######################################################

    def get_or_create_user(self, username):

        self.cursor.execute(
            "SELECT user_id FROM users WHERE username=%s",
            (username,)
        )

        row = self.cursor.fetchone()

        if row:
            return row[0]

        self.cursor.execute(
            """
            INSERT INTO users(username)
            VALUES(%s)
            RETURNING user_id
            """,
            (username,)
        )

        return self.cursor.fetchone()[0]

    ######################################################
    # MATCH
    ######################################################

    def get_or_create_match(self, user_id, match_name):

        self.cursor.execute(
            """
            SELECT match_id
            FROM matches
            WHERE user_id=%s
            AND match_name=%s
            """,
            (
                user_id,
                match_name
            )
        )

        row = self.cursor.fetchone()

        if row:
            return row[0]

        self.cursor.execute(
            """
            INSERT INTO matches(
                user_id,
                match_name
            )

            VALUES(%s,%s)

            RETURNING match_id
            """,

            (
                user_id,
                match_name
            )

        )

        return self.cursor.fetchone()[0]

    ######################################################
    # BALL
    ######################################################

    def save_delivery(self, delivery):

        user_id = self.get_or_create_user(
            delivery["user"]
        )

        match_id = self.get_or_create_match(

            user_id,

            delivery["match"]

        )

        self.cursor.execute(
            """
            INSERT INTO ball_tracking(

                match_id,

                over_number,
                ball_number,

                pitch_x,
                pitch_y,

                impact_x,
                impact_y,

                stump_line,

                ball_length,

                stump_x,
                stump_y,
               

                batting_stump,
                bowling_stump,

                stump_image,

                ball_overlay_x,
                ball_overlay_y,

                ball_line,
                batsman_side,
              

                pitch_result,
                impact_result,
                hitting_result

            )

            VALUES(

                %s,

                %s, %s,

                %s, %s,

                %s, %s,

                %s,

                %s,

                %s, %s,

                %s, %s,

                %s,

                %s,
                %s,
                %s,

                %s,

                %s, %s, %s

            )
            """,

            (

                match_id,

                delivery["over"],
                delivery["ball"],

                delivery["pitch_x"],
                delivery["pitch_y"],

                delivery["impact_x"],
                delivery["impact_y"],

                delivery["stump_line"],

                delivery["ball_length"],

                delivery["stump_x"],
                delivery["stump_y"],
             

                json.dumps(delivery["batting_stump"]),
                json.dumps(delivery["bowling_stump"]),

                delivery["stump_image"],

                delivery["ball_overlay_x"],
                delivery["ball_overlay_y"],

                delivery["ball_line"],
                delivery["batsman_side"] ,

                delivery["pitch_result"],
                delivery["impact_result"],
                delivery["hitting_result"]

            )

        )

        print("✅ Delivery Saved")