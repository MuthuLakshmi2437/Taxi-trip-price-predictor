import streamlit as st
import pandas as pd
import pickle

# Load model, scaler and columns
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("columns.pkl", "rb") as f:
    columns = pickle.load(f)

st.set_page_config(page_title="Taxi Trip Price Prediction", page_icon="🚖")

st.title("🚖 Taxi Trip Price Prediction")

# ---------- Numeric Inputs ----------
trip_distance = st.number_input(
    "Trip Distance (km)", min_value=0.0, value=10.0
)

passenger_count = st.number_input(
    "Passenger Count", min_value=1, max_value=10, value=2
)

base_fare = st.number_input(
    "Base Fare", min_value=0.0, value=50.0
)

per_km_rate = st.number_input(
    "Per Km Rate", min_value=0.0, value=15.0
)

per_min_rate = st.number_input(
    "Per Minute Rate", min_value=0.0, value=2.0
)

trip_duration = st.number_input(
    "Trip Duration (Minutes)", min_value=1.0, value=20.0
)

# ---------- Categorical Inputs ----------
time = st.selectbox(
    "Time of Day",
    ["Morning", "Evening", "Night"]
)

day = st.selectbox(
    "Day Type",
    ["Weekday", "Weekend"]
)

traffic = st.selectbox(
    "Traffic Condition",
    ["Low", "Medium", "High"]
)

weather = st.selectbox(
    "Weather",
    ["Clear", "Rain", "Snow"]
)

# ---------- Prediction ----------
if st.button("Predict Fare"):

    data = {col: 0 for col in columns}

    # Numeric columns
    data["Trip_Distance_km"] = trip_distance
    data["Passenger_Count"] = passenger_count
    data["Base_Fare"] = base_fare
    data["Per_Km_Rate"] = per_km_rate
    data["Per_Minute_Rate"] = per_min_rate
    data["Trip_Duration_Minutes"] = trip_duration

    # Time
    if "Time_of_Day_Morning" in data and time == "Morning":
        data["Time_of_Day_Morning"] = 1

    if "Time_of_Day_Evening" in data and time == "Evening":
        data["Time_of_Day_Evening"] = 1

    if "Time_of_Day_Night" in data and time == "Night":
        data["Time_of_Day_Night"] = 1

    # Weekend
    if "Day_of_Week_Weekend" in data and day == "Weekend":
        data["Day_of_Week_Weekend"] = 1

    # Traffic
    if "Traffic_Conditions_Low" in data and traffic == "Low":
        data["Traffic_Conditions_Low"] = 1

    if "Traffic_Conditions_Medium" in data and traffic == "Medium":
        data["Traffic_Conditions_Medium"] = 1

    # High traffic -> both remain 0 (reference category)

    # Weather
    if "Weather_Rain" in data and weather == "Rain":
        data["Weather_Rain"] = 1

    if "Weather_Snow" in data and weather == "Snow":
        data["Weather_Snow"] = 1

    # Clear weather -> both remain 0

    input_df = pd.DataFrame([data])

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    st.success(f"Predicted Taxi Fare: ₹ {prediction[0]:.2f}")

    with st.expander("Debug"):
        st.write(input_df)
        st.write(prediction)
