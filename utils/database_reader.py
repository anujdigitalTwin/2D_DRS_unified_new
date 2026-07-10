import psycopg2


class DatabaseReader:

    def __init__(self):

        self.conn = psycopg2.connect(
            host="localhost",
            database="EdgePlayTrackingDB",
            user="postgres",
            password="admin",
            port=5432
        )

        self.cursor = self.conn.cursor()

    def _rows_to_dict(self, rows):

        deliveries = []

        for row in rows:

            deliveries.append({

                "delivery_no": row[0],

                "pitch_point": [row[1], row[2]],

                "ball_length": row[3],

                "stump_image": row[4],

                "batting_stump": row[5],

                "bowling_stump": row[6],

                "pitch_result": row[7],

                "impact_result": row[8],

                "hitting_result": row[9],

                "ball_line": row[10],

                "ball_point": [
                    row[11],
                    row[12]
                ],
                "batsman_side": row[13]

            })

        return deliveries

   

    def get_all_deliveries(self):

        self.cursor.execute("""

            SELECT
                tracking_id,
                pitch_x,
                pitch_y,
                ball_length,
                stump_image,
                batting_stump,
                bowling_stump,
                pitch_result,
                impact_result,
                hitting_result,
                ball_line,
                ball_overlay_x,
                ball_overlay_y,
                batsman_side

            FROM ball_tracking

            ORDER BY tracking_id

        """)

        return self._rows_to_dict(self.cursor.fetchall())

    ########################################################

    def get_latest_delivery(self):

        self.cursor.execute("""

            SELECT
                tracking_id,
                pitch_x,
                pitch_y,
                ball_length,
                stump_image,
                batting_stump,
                bowling_stump,
                pitch_result,
                impact_result,
                hitting_result,
                ball_line,
                ball_overlay_x,
                ball_overlay_y,
                batsman_side
            FROM ball_tracking

            ORDER BY tracking_id DESC

            LIMIT 1

        """)

        return self._rows_to_dict(self.cursor.fetchall())

    ########################################################

    def get_last_n(self, n):

        self.cursor.execute("""

            SELECT
                tracking_id,
                pitch_x,
                pitch_y,
                ball_length,
                stump_image,
                batting_stump,
                bowling_stump,
                pitch_result,
                impact_result,
                hitting_result,
                ball_line,
                ball_overlay_x,
                ball_overlay_y,
                batsman_side

            FROM ball_tracking

            ORDER BY tracking_id DESC

            LIMIT %s

        """, (n,))

        rows = self.cursor.fetchall()

        rows.reverse()

        return self._rows_to_dict(rows)

    ########################################################

    def get_delivery(self, delivery_no):

        self.cursor.execute("""

            SELECT
                tracking_id,
                pitch_x,
                pitch_y,
                ball_length,
                stump_image,
                batting_stump,
                bowling_stump,
                pitch_result,
                impact_result,
                hitting_result,
                ball_line,
                ball_overlay_x,
                ball_overlay_y,
                batsman_side

            FROM ball_tracking

            WHERE tracking_id=%s

        """, (delivery_no,))

        return self._rows_to_dict(self.cursor.fetchall())

    ########################################################

    def get_deliveries(self, delivery_numbers):

        self.cursor.execute("""

            SELECT
                tracking_id,
                pitch_x,
                pitch_y,
                ball_length,
                stump_image,
                batting_stump,
                bowling_stump,
                pitch_result,
                impact_result,
                hitting_result,
                ball_line,
                ball_overlay_x,
                ball_overlay_y,
                batsman_side

            FROM ball_tracking

            WHERE tracking_id = ANY(%s)

            ORDER BY tracking_id

        """, (delivery_numbers,))

        return self._rows_to_dict(self.cursor.fetchall())
    ########################################################

    def get_latest_reference(self):

        self.cursor.execute("""

            SELECT
                stump_image,
                batting_stump,
                bowling_stump

            FROM ball_tracking

            ORDER BY tracking_id DESC

            LIMIT 1

        """)

        row = self.cursor.fetchone()

        if row is None:
            return None

        return {

            "stump_image": row[0],
            "batting_stump": row[1],
            "bowling_stump": row[2]

        }