from mysql.connector import Error
import mysql.connector
from datetime import datetime
import cv2
from heatmap import generate_heatmap_blob
import time

DB_SAVE_INTERVAL = 60  # Save every 60 seconds (1 minute)

# Database settings
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'Dell@123',
    'database': 'count_people',
    'auth_plugin': 'mysql_native_password'
}


# -----------------------
# Database Functions
# -----------------------
def get_db_connection():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as e:
        print(f"❌ Database connection error: {e}")
        return None


def extract_floor_from_cam_id(cam_id):
    """Extract floor information from camera ID"""
    try:
        if '-floor' in cam_id.lower():
            parts = cam_id.lower().split('-floor')
            if len(parts) > 1:
                floor_num = parts[1].split('_')[0].split('-')[0]
                return f"floor{floor_num}"
        return None
    except:
        return None


def save_camera_data_to_db(camera_id, occupancy, entered, exited, event_type, heatmap_blob, floor_id=None):
    """
    Save camera data to database - heatmap_blob must NOT be None
    """
    if heatmap_blob is None:
        print(f"⚠️ [{camera_id}] Skipping upload - heatmap_blob is None")
        return False

    conn = get_db_connection()
    if not conn:
        return False

    try:
        cursor = conn.cursor()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        sql = """
              INSERT INTO camera_people_count
              (camera_id, timestamp, heatmap_image, occupancy, entered, exited, event_type, floor_id)
              VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
              """

        cursor.execute(sql, (camera_id, timestamp, heatmap_blob, occupancy, entered, exited, event_type, floor_id))
        conn.commit()
        cursor.close()
        conn.close()

        print(
            f"✅ [{camera_id}] Uploaded: Occupancy={occupancy}, Entry={entered}, Exit={exited}, Floor={floor_id}")
        return True
    except Error as e:
        print(f"❌ DB save error [{camera_id}]: {e}")
        if conn:
            conn.close()
        return False


def save_floor_occupancy_to_db(floor_id, total_entry, total_exit, occupancy, heatmap_blob=None):
    """
    Save floor-wise occupancy data
    Occupancy = Total Entry - Total Exit
    """
    conn = get_db_connection()
    if not conn:
        return False

    try:
        cursor = conn.cursor()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        sql = """
              INSERT INTO floor_occupancy
              (floor_id, timestamp, total_entry, total_exit, occupancy, heatmap_image)
              VALUES (%s, %s, %s, %s, %s, %s)
              """

        cursor.execute(sql, (floor_id, timestamp, total_entry, total_exit, occupancy, heatmap_blob))
        conn.commit()
        cursor.close()
        conn.close()

        print(f"✅ [FLOOR-{floor_id}] Entry={total_entry}, Exit={total_exit}, Occupancy={occupancy}")
        return True
    except Error as e:
        print(f"❌ Floor occupancy save error [{floor_id}]: {e}")
        if conn:
            conn.close()
        return False


def save_gender_age_data(camera_id, gender, age, floor_id=None):
    """
    Save gender and age data for a camera
    Prevents redundant entries by checking if same data exists within last 5 minutes
    """
    conn = get_db_connection()
    if not conn:
        return False

    try:
        cursor = conn.cursor()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Check if similar entry exists in last 5 minutes
        check_sql = """
                    SELECT COUNT(*)
                    FROM gender_age_data
                    WHERE camera_id = %s
                      AND gender = %s
                      AND ABS(age - %s) <= 2
                      AND timestamp \
                        > DATE_SUB(NOW() \
                        , INTERVAL 5 MINUTE)
                    """
        cursor.execute(check_sql, (camera_id, gender, age))
        count = cursor.fetchone()[0]

        if count > 0:
            cursor.close()
            conn.close()
            return False  # Skip redundant entry

        # Insert new entry
        insert_sql = """
                     INSERT INTO gender_age_data
                         (camera_id, timestamp, gender, age, floor_id)
                     VALUES (%s, %s, %s, %s, %s)
                     """

        cursor.execute(insert_sql, (camera_id, timestamp, gender, age, floor_id))
        conn.commit()
        cursor.close()
        conn.close()

        print(f"✅ [{camera_id}] Gender/Age saved: {gender}, Age {age}")
        return True
    except Error as e:
        print(f"❌ Gender/Age save error [{camera_id}]: {e}")
        if conn:
            conn.close()
        return False


def upload_heatmap_to_mysql(camera_id, image_bgr):
    try:
        success, encoded = cv2.imencode(".jpg", image_bgr)
        if not success:
            return

        blob = encoded.tobytes()

        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        sql = """
              INSERT INTO hourly_heatmaps (camera_id, timestamp, heatmap_image)
              VALUES (%s, NOW(), %s)
              """
        cursor.execute(sql, (camera_id, blob))
        conn.commit()
        cursor.close()
        conn.close()

        print(f"📡 Hourly heatmap uploaded to DB: {camera_id}")

    except Exception as e:
        print("❌ DB hourly heatmap upload error:", e)


# -----------------------
# FIXED: Database Worker
# -----------------------
def database_worker(stop_event, global_stats, camera_configs):
    print(f"💾 Database worker started - uploading every {DB_SAVE_INTERVAL} seconds")
    last_save_time = time.time()

    # Track last uploaded values to detect changes
    last_uploaded_values = {}

    # Track floors
    floors_in_system = set()
    for config in camera_configs:
        floor_id = extract_floor_from_cam_id(config.cam_id)
        if floor_id:
            floors_in_system.add(floor_id)

    print(f"📍 Detected floors: {floors_in_system}")

    while not stop_event.is_set():
        current_time = time.time()

        # Upload every 60 seconds (1 minute)
        if current_time - last_save_time >= DB_SAVE_INTERVAL:
            print(f"\n{'=' * 60}")
            print(f"💾 Starting DB upload cycle at {datetime.now().strftime('%H:%M:%S')}")
            print(f"{'=' * 60}")

            # Reset floor aggregates
            floor_data = {}
            for floor_id in floors_in_system:
                floor_data[floor_id] = {
                    'entry': 0,
                    'exit': 0,
                    'cameras': []
                }

            # Process each camera
            for config in camera_configs:
                cam_id = config.cam_id
                floor_id = extract_floor_from_cam_id(cam_id)

                # Get heatmap data
                heatmap_data = global_stats.get(f'{cam_id}_heatmap')
                tracked_count = global_stats.get(f'{cam_id}_tracked_count', 0)
                background = global_stats.get(f'{cam_id}_last_frame', None)
                heatmap_blob = generate_heatmap_blob(heatmap_data, tracked_count, background)

                # Get current values
                occupancy = global_stats.get(f'{cam_id}_occupancy', 0)
                entered = global_stats.get(f'{cam_id}_entry', 0)
                exited = global_stats.get(f'{cam_id}_exit', 0)

                print(f"\n🔍 {cam_id}: Entry={entered}, Exit={exited}, Occupancy={occupancy}")

                # Check if values changed
                last_key = f"{cam_id}_last"
                last_values = last_uploaded_values.get(last_key, {'occupancy': -1, 'entered': -1, 'exited': -1})

                values_changed = (
                        last_values['occupancy'] != occupancy or
                        last_values['entered'] != entered or
                        last_values['exited'] != exited
                )

                # Insert if values changed OR first time OR non-zero values
                if values_changed or last_key not in last_uploaded_values or entered > 0 or exited > 0:

                    if config.cam_type == "entry":
                        if entered > 0 or last_key not in last_uploaded_values:
                            save_camera_data_to_db(cam_id, 0, entered, 0, 'entry', heatmap_blob, floor_id)

                    elif config.cam_type == "exit":
                        if exited > 0 or last_key not in last_uploaded_values:
                            save_camera_data_to_db(cam_id, 0, 0, exited, 'exit', heatmap_blob, floor_id)

                    elif config.cam_type == "entry_exit":
                        if entered > 0 or exited > 0 or last_key not in last_uploaded_values:
                            save_camera_data_to_db(cam_id, 0, entered, exited, 'entry_exit', heatmap_blob, floor_id)

                    elif config.cam_type == "occupancy":
                        peak_key = f'{cam_id}_peak'
                        peak_value = global_stats.get(peak_key, occupancy)
                        save_camera_data_to_db(cam_id, peak_value, 0, 0, 'peak_occupancy', heatmap_blob, floor_id)
                        global_stats[peak_key] = 0

                    # Update last uploaded values
                    last_uploaded_values[last_key] = {
                        'occupancy': occupancy,
                        'entered': entered,
                        'exited': exited
                    }
                else:
                    print(f"⏭️ [{cam_id}] Skipping - no change")

                # Aggregate floor data (use current accumulated values)
                if floor_id and floor_id in floor_data:
                    floor_data[floor_id]['entry'] = global_stats.get(f'{floor_id}_entry', 0)
                    floor_data[floor_id]['exit'] = global_stats.get(f'{floor_id}_exit', 0)
                    floor_data[floor_id]['cameras'].append(cam_id)

                # ========================================
                # FIXED: Process Gender/Age data - Max Detection Logic
                # ========================================
                max_detection = global_stats.get(f'{cam_id}_max_gender_age', None)

                if max_detection and max_detection['count'] > 0:
                    gender_age_data = max_detection['data']
                    detection_count = max_detection['count']

                    print(f"👥 {cam_id}: Processing max detection with {detection_count} faces")

                    # Save all faces from the maximum detection frame
                    saved_count = 0
                    for gender, age in gender_age_data:
                        if gender is not None and age is not None:
                            if save_gender_age_data(cam_id, gender, age, floor_id):
                                saved_count += 1

                    print(f"✅ {cam_id}: Saved {saved_count}/{detection_count} gender/age records")

                    # Clear the max detection after processing
                    global_stats[f'{cam_id}_max_gender_age'] = {
                        'count': 0,
                        'data': [],
                        'timestamp': datetime.now()
                    }

            # Save floor-wise occupancy
            print(f"\n{'=' * 60}")
            print("📊 Floor-wise aggregation:")
            for floor_id, data in floor_data.items():
                if data['cameras']:
                    total_entry = data['entry']
                    total_exit = data['exit']
                    occupancy = total_entry - total_exit

                    print(f"  {floor_id}: Entry={total_entry}, Exit={total_exit}, Occupancy={occupancy}")

                    # Check if floor values changed
                    floor_key = f"floor_{floor_id}_last"
                    last_floor_values = last_uploaded_values.get(floor_key, {'entry': -1, 'exit': -1})

                    floor_changed = (
                            last_floor_values['entry'] != total_entry or
                            last_floor_values['exit'] != total_exit
                    )

                    if floor_changed or floor_key not in last_uploaded_values or total_entry > 0 or total_exit > 0:
                        save_floor_occupancy_to_db(floor_id, total_entry, total_exit, occupancy)

                        last_uploaded_values[floor_key] = {
                            'entry': total_entry,
                            'exit': total_exit
                        }
                    else:
                        print(f"  ⏭️ [FLOOR-{floor_id}] Skipping - no change")

            last_save_time = current_time
            print(f"{'=' * 60}")
            print(f"✅ Upload cycle completed at {datetime.now().strftime('%H:%M:%S')}")
            print(f"{'=' * 60}\n")

        time.sleep(5)  # Check every 5 seconds

    print("🛑 Database worker stopped")