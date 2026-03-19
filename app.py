import pickle
import streamlit as st
import pandas as pd



st.title("Swiggy Delivery Time Prediction")
st.image(r"https://www.thearcweb.com/_next/image?url=https%3A%2F%2Fstatic.thearcweb.com%2Fimages%2FPROD%2FPROD-94d963ea-d966-47bf-a6a8-60518888a33e.jpeg%3Fw%3D90%26q%3D100&w=1024&q=100")


df = pd.read_csv(r'swiggy_demographic.csv')
df.drop(columns=['rider_id', 'is_weekend', 'order_date', 'order_day'], inplace=True)
df = df[df['restaurant_latitude'].isna() == False]
df['age'] = df.groupby(by=['city_name'])['age'].transform(lambda x: x.fillna(int(x.mean())))
df['ratings'] = df.groupby(by=['city_name'])['ratings'].transform(lambda x: x.fillna(int(x.mean())))
df['festival'] = df.groupby(by=['city_name'])['festival'].transform(lambda x: x.fillna(x.mode()[0]))
df['city_type'] = df.groupby(by=['city_name'])['city_type'].transform(lambda x: x.fillna(x.mode()[0]))
df['weather'] = df.groupby(by=['city_name', 'order_month'])['weather'].transform(lambda x: x.fillna(x.mode()[0]))
df['traffic'] = df.groupby(by=['city_name', 'order_month'])['traffic'].transform(lambda x: x.fillna(x.mode()[0]))
df['multiple_deliveries'] = df.groupby(by=['city_name'])['multiple_deliveries'].transform(lambda x: x.fillna(x.mode()[0]))
df = df.astype({
    'age': 'uint8',
    'vehicle_condition': 'uint8',
    'multiple_deliveries': 'uint8',
})
df.reset_index(inplace=True)
df.drop(columns='index', inplace=True)


with open(r'model.pkl', 'rb') as file:
  model = pickle.load(file)


AGE = st.number_input("Enter the Age", min_value=18, max_value=100, placeholder="Enter the age of the delivery person")
RATINGS = st.number_input("Enter the rating", min_value=0.0, max_value=5.0, step=0.1, placeholder="Enter the rating of the delivery person")
WEATHER = st.selectbox("Select the weather condition", df['weather'].unique(), placeholder="Select the weather condition")
TRAFFIC = st.selectbox("Select the Traffic Condition", df['traffic'].unique(), placeholder="Select the traffic condition")
VEHICLE_CONDITION = st.selectbox("Select the vehicle condition", df['vehicle_condition'].unique(), placeholder="Select the vehicle condition")
TYPE_OF_VEHICLE = st.selectbox("Select the type of vehicle", df['type_of_vehicle'].unique(), placeholder="Select the type of vehicle")
MULTIPLE_DELIVERIES = st.number_input("Enter the number of orders to be delivered", min_value=0, placeholder="Enter the number of orders to be delivered")
FESTIVAL = st.selectbox("Is there any festival", df['festival'].unique(), placeholder="Is there any festival")
CITY_TYPE = st.selectbox('Select the city type', df['city_type'].unique(), placeholder="Select the city type")
ORDER_DAY_OF_WEEK = st.selectbox("Select the day of the week", df['order_day_of_week'].unique(), placeholder="Select the day of the week")
DISTANCE = st.number_input("Enter the distance betweenrestaurant and delivery location in kilometers", min_value=0.0, step=0.000001, placeholder="Enter the distance between restaurant and delivery location in kilometers")


input_data = pd.DataFrame({
  'age': [AGE],
  'ratings': [RATINGS],
  'weather': [WEATHER],
  'traffic': [TRAFFIC],
  'vehicle_condition': [VEHICLE_CONDITION],
  'type_of_vehicle': [TYPE_OF_VEHICLE],
  'multiple_deliveries': [MULTIPLE_DELIVERIES],
  'festival': [FESTIVAL],
  'city_type': [CITY_TYPE],
  'order_day_of_week': [ORDER_DAY_OF_WEEK],
  'distance': [DISTANCE]
})


if DISTANCE and st.button("Predict"):
  result = model.predict(input_data)
  st.success(f"The predicted Delivery Time is: {round(result[0])} minutes", icon="🚀")
else:
  st.info("Please fill in the details and click on the Predict button to get the delivery time prediction.", icon="ℹ️")