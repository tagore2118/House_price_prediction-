import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
import pickle
from sklearn.preprocessing import MinMaxScaler
import time 
import numpy as np
st.title('House Price Prediction Using ML')

st.image('https://miro.medium.com/0*6odQHEjAdp40W2Nc.png')

st.write('''We are passionate learners exploring the field of Machine Learning and Artificial Intelligence through practical projects. This project focuses on understanding data, developing predictive models, and solving real-world problems using Python. Our goal is to gain hands-on experience, strengthen analytical skills, and continuously improve our knowledge of machine learning technologies.''')

data = fetch_california_housing()
df = pd.DataFrame(data.data,columns = data.feature_names)
df['MedHouseVal'] = data.target

X = df.iloc[:, :-2]

scaler = MinMaxScaler()
scaled_X = scaler.fit_transform(X)

st.sidebar.title('Select House Features🏠')
st.sidebar.image('https://miro.medium.com/1*tRupLU-m0fRDh4zbazNUew.gif')
all_value = []
for i in X.columns:
    value = st.sidebar.slider(f'Select {i} value')
    all_value.append(value)

final_data = [all_value]
final_data = scaler.transform(final_data)

with open('chatgpt_for_house.pkl','rb') as f:
    chatgpt = pickle.load(f)
print('Model Loaded Successfully!!!!')

price = chatgpt.predict(final_data)[0]

if price:
    with st.spinner('Wait for price prediction...'):
        time.sleep(5)
    st.success(f'Predicted price is: $ {np.abs(round(price*100000,2))}')