from fastapi import FastAPI, Request ,APIRouter
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from datetime import datetime
from fastapi import APIRouter
from datetime import datetime
from database import get_db_connection
from queries import fetch_gender_age_data

from validation import FloorData
from queries import fetch_gender_age_data
from database import get_db_connection

app = FastAPI(title="People Counting Dashboard API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------
# AGE GROUP LOGIC
# -------------------------------------------------------
def compute_age_groups(gender_age_rows):
    age_groups = {
        "0+": 0,
        "10+": 0,
        "20+": 0,
        "30+": 0,
        "40+": 0,
        "50+": 0,
        "60+": 0,
        "70+": 0
    }

    for row in gender_age_rows:
        age = int(row.get("age", 0))

        if age <= 10:
            age_groups["0+"] += 1
        elif age <= 20:
            age_groups["10+"] += 1
        elif age <= 30:
            age_groups["20+"] += 1
        elif age <= 40:
            age_groups["30+"] += 1
        elif age <= 50:
            age_groups["40+"] += 1
        elif age <= 60:
            age_groups["50+"] += 1
        elif age <= 70:
            age_groups["60+"] += 1
        else:
            age_groups["70+"] += 1

    return age_groups


# -------------------------------------------------------
# FLOOR-DASHBOARD ENDPOINT
# -------------------------------------------------------
@app.get("/floor-dashboard", response_model=List[FloorData])
def get_floor_dashboard():

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT floor_id, camera_id, entered, exited, occupancy
        FROM camera_people_count
        ORDER BY floor_id, camera_id
    """)
    camera_rows = cursor.fetchall()

    cursor.close()
    conn.close()

    gender_rows = fetch_gender_age_data()

    gender_map = {}
    camera_age_map = {}

    for row in gender_rows:
        key = (row["floor_id"], row["camera_id"])

        gender_map.setdefault(key, {"male": 0, "female": 0})
        camera_age_map.setdefault(key, [])

        if str(row["gender"]) == "1":
            gender_map[key]["male"] += 1
        else:
            gender_map[key]["female"] += 1

        camera_age_map[key].append(row)

    grouped = {}

    for row in camera_rows:
        floor_id = row["floor_id"]
        camera_id = row["camera_id"]
        key = (floor_id, camera_id)

        male = gender_map.get(key, {}).get("male", 0)
        female = gender_map.get(key, {}).get("female", 0)
        age_groups = compute_age_groups(camera_age_map.get(key, []))

        grouped.setdefault(floor_id, {})

        grouped[floor_id].setdefault(camera_id, {
            "camera_id": camera_id,
            "entry": 0,
            "exit": 0,
            "male": 0,
            "female": 0,
            "occupancy": 0,
            "age_groups": {}
        })

        grouped[floor_id][camera_id]["entry"] += row["entered"]
        grouped[floor_id][camera_id]["exit"] += row["exited"]

        grouped[floor_id][camera_id]["male"] = male
        grouped[floor_id][camera_id]["female"] = female
        grouped[floor_id][camera_id]["age_groups"] = age_groups

        occupancy = grouped[floor_id][camera_id]["entry"] - grouped[floor_id][camera_id]["exit"]
        grouped[floor_id][camera_id]["occupancy"] = max(occupancy, 0)

    result = [
        {"floor": f"Floor {floor_id}", "cameras": list(cameras.values())}
        for floor_id, cameras in grouped.items()
    ]

    return result



# -------------------------------------------------------
# FLOOR-SUMMARY ENDPOINT
# -------------------------------------------------------
@app.get("/floor-summary")
def get_floor_summary():

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT floor_id, SUM(entered) AS total_entry, SUM(exited) AS total_exit
        FROM camera_people_count
        GROUP BY floor_id
    """)

    camera_rows = cursor.fetchall()
    cursor.close()
    conn.close()

    gender_rows = fetch_gender_age_data()

    gender_map = {}
    floor_age_map = {}

    for row in gender_rows:
        floor_id = row["floor_id"]

        gender_map.setdefault(floor_id, {"male": 0, "female": 0})
        floor_age_map.setdefault(floor_id, [])

        if str(row["gender"]) == "1":
            gender_map[floor_id]["male"] += 1
        else:
            gender_map[floor_id]["female"] += 1

        floor_age_map[floor_id].append(row)

    result = []

    for row in camera_rows:
        floor_id = row["floor_id"]

        total_entry = row["total_entry"] or 0
        total_exit = row["total_exit"] or 0
        occupancy = max(total_entry - total_exit, 0)

        male = gender_map.get(floor_id, {}).get("male", 0)
        female = gender_map.get(floor_id, {}).get("female", 0)

        age_groups = compute_age_groups(floor_age_map.get(floor_id, []))

        result.append({
            "floor": f"Floor {floor_id}",
            "total_entry": total_entry,
            "total_exit": total_exit,
            "occupancy": occupancy,
            "male": male,
            "female": female,
            "age_groups": age_groups
        })

    return result







from fastapi import Request, APIRouter
from datetime import datetime
from database import get_db_connection
from queries import fetch_gender_age_data

router = APIRouter()

@router.post("/dashboard-summary")
async def get_dashboard(request: Request):

    # ------------------------------
    # 1️⃣ READ DATE FROM REQUEST BODY
    # ------------------------------
    body = await request.json()
    requested_date = body.get("date")

    if not requested_date:
        return {"error": True, "message": "Please provide date: {'date': 'YYYY-MM-DD'}"}

    try:
        date_to_fetch = datetime.strptime(requested_date, "%Y-%m-%d").date()
    except:
        return {"error": True, "message": "Invalid date format. Use YYYY-MM-DD"}

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # ------------------------------
    # 2️⃣ TOTAL ENTRY / EXIT FOR THAT DAY
    # ------------------------------
    cursor.execute("""
        SELECT SUM(entered) AS total_entry, SUM(exited) AS total_exit
        FROM camera_people_count
        WHERE DATE(timestamp) = %s
    """, (date_to_fetch,))

    totals = cursor.fetchone()
    total_entry_today = totals["total_entry"] or 0
    total_exit_today = totals["total_exit"] or 0

    # 🚨 If NO DATA EXISTS – RETURN MESSAGE
    if total_entry_today == 0 and total_exit_today == 0:
        cursor.close()
        conn.close()
        return {
            "error": True,
            "message": f"No data available for {requested_date}"
        }

    # Always positive number
    current_people = abs(total_entry_today - total_exit_today)

    # ------------------------------
    # 3️⃣ HOURLY ENTRY DATA (0-23)
    # ------------------------------
    cursor.execute("""
        SELECT HOUR(timestamp) AS hour, SUM(entered) AS visitors
        FROM camera_people_count
        WHERE DATE(timestamp) = %s
        GROUP BY hour
        ORDER BY hour
    """, (date_to_fetch,))

    hourly_rows = cursor.fetchall()

    hourlyData = [{"hour": h, "visitors": 0} for h in range(24)]

    for row in hourly_rows:
        hourlyData[row["hour"]]["visitors"] = row["visitors"] or 0

    peakHour = max(hourlyData, key=lambda x: x["visitors"])["hour"]
    peakCount = max(hourlyData, key=lambda x: x["visitors"])["visitors"]

    # ------------------------------
    # 4️⃣ FLOOR SUMMARY
    # ------------------------------
    cursor.execute("""
        SELECT floor_id, SUM(entered) AS entry, SUM(exited) AS total_exit
        FROM camera_people_count
        WHERE DATE(timestamp) = %s
        GROUP BY floor_id
        ORDER BY floor_id
    """, (date_to_fetch,))

    floor_rows = cursor.fetchall()

    floors = []
    for row in floor_rows:
        entry = row["entry"] or 0
        exit = row["total_exit"] or 0

        floors.append({
            "id": row["floor_id"],
            "name": f"Floor {row['floor_id']}",
            "current": abs(entry - exit),
            "entry": entry,
            "exit": exit,
            "capacity": 100  # static
        })

    # ------------------------------
    # 5️⃣ GENDER + AGE GROUP DATA
    # ------------------------------
    gender_rows = fetch_gender_age_data()

    male_count = 0
    female_count = 0

    # 10-year bucket age groups
    age_groups = {
        "0+": 0,
        "10+": 0,
        "20+": 0,
        "30+": 0,
        "40+": 0,
        "50+": 0,
        "60+": 0,
        "70+": 0
    }

    for row in gender_rows:
        if str(row["gender"]) == "1":
            male_count += 1
        else:
            female_count += 1

        age = int(row["age"])
        if age <= 10: age_groups["0+"] += 1
        elif age <= 20: age_groups["10+"] += 1
        elif age <= 30: age_groups["20+"] += 1
        elif age <= 40: age_groups["30+"] += 1
        elif age <= 50: age_groups["40+"] += 1
        elif age <= 60: age_groups["50+"] += 1
        elif age <= 70: age_groups["60+"] += 1
        else: age_groups["70+"] += 1

    # Convert to list with percentage
    total_visitors = male_count + female_count
    ageGroupsOutput = []

    for key, count in age_groups.items():
        percentage = (count / total_visitors * 100) if total_visitors > 0 else 0
        ageGroupsOutput.append({
            "range": key,
            "count": count,
            "percentage": round(percentage, 2)
        })

    cursor.close()
    conn.close()

    # ------------------------------
    # 6️⃣ FINAL RESPONSE
    # ------------------------------
    return {
        "error": False,
        "date": requested_date,
        "currentPeople": current_people,
        "maleCount": male_count,
        "femaleCount": female_count,
        "totalToday": total_entry_today,
        "peakHour": peakHour,
        "peakCount": peakCount,
        "floors": floors,
        "ageGroups": ageGroupsOutput,
        "hourlyData": hourlyData
    }

app.include_router(router)
