from database import get_db_connection


def fetch_floor_summary():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT floor_id, timestamp, total_entry, total_exit, occupancy, heatmap_image
        FROM floor_occupancy
        ORDER BY timestamp DESC
    """)

    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows


def fetch_camera_data():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT camera_id, floor_id, timestamp, event_type, occupancy, entered, exited, heatmap_image
        FROM camera_people_count
        ORDER BY timestamp DESC
    """)

    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows


def fetch_gender_age_data():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT camera_id, floor_id, gender, age
        FROM gender_age_data
    """)

    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows
