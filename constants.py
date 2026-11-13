FEATURE_COLUMNS = [
    "Fast_Food_Meals_Per_Week",
    "Average_Daily_Calories",
    "Physical_Activity_Hours_Per_Week",
    "Sleep_Hours_Per_Day",
    "Energy_Level_Score",
    "Doctor_Visits_Per_Year",
    "BMI",
]

DEFAULTS = {
    "fast_food": 2.0, "calories": 2500.0, "activity": 4.0,
    "sleep": 7.0, "energy": 6.0, "doctor": 3.0, "bmi": 25.0,
}

# 三种身份对应的示例数据（不进入模型，只用于预填演示）
SAMPLE_DATA = {
    "老年": {"fast_food": 2.0, "calories": 2200.0, "activity": 1.0,
             "sleep": 6.0, "energy": 4.0, "doctor": 10.0, "bmi": 27.5},
    "中年": {"fast_food": 4.0, "calories": 2600.0, "activity": 4.0,
             "sleep": 7.0, "energy": 6.0, "doctor": 5.0, "bmi": 25.0},
    "学生": {"fast_food": 6.0, "calories": 3000.0, "activity": 3.0,
             "sleep": 5.0, "energy": 5.0, "doctor": 2.0, "bmi": 22.0},
}
