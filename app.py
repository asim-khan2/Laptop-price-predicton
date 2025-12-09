import streamlit as st
import pickle
import numpy as np
import pandas as pd

# import the model
pipe = pickle.load(open('pipe.pkl','rb'))
df = pickle.load(open('df.pkl','rb'))

st.title("Laptop Predictor")

# brand
company = st.selectbox('Brand', df['Company'].unique())

# type of laptop
laptop_type = st.selectbox('Type', df['TypeName'].unique())  # renamed from 'type'

# Ram
ram = st.selectbox('RAM(in GB)', [2,4,6,8,12,16,24,32,64])

# weight
weight = st.number_input('Weight of the Laptop')

# Touchscreen
touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])

# IPS
ips = st.selectbox('IPS', ['No', 'Yes'])

# screen size
screen_size = st.slider('Scrensize in inches', 10.0, 18.0, 13.0)

# resolution
resolution = st.selectbox(
    'Screen Resolution',
    ['1920x1080','1366x768','1600x900','3840x2160',
     '3200x1800','2880x1800','2560x1600','2560x1440','2304x1440']
)

# cpu
cpu = st.selectbox('CPU', df['Cpu brand'].unique())

hdd = st.selectbox('HDD(in GB)', [0,128,256,512,1024,2048])

ssd = st.selectbox('SSD(in GB)', [0,8,128,256,512,1024])

gpu = st.selectbox('GPU', df['Gpu brand'].unique())

os = st.selectbox('OS', df['os'].unique())

if st.button('Predict Price'):
    # convert yes/no to 1/0
    if touchscreen == 'Yes':
        touchscreen_val = 1
    else:
        touchscreen_val = 0

    if ips == 'Yes':
        ips_val = 1
    else:
        ips_val = 0

    # calculate PPI
    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2) + (Y_res**2))**0.5 / screen_size

    # query as object array (IMPORTANT FIX)
    query = np.array(
        [
            company,
            laptop_type,
            ram,
            weight,
            touchscreen_val,
            ips_val,
            ppi,
            cpu,
            hdd,
            ssd,
            gpu,
            os
        ],
        dtype=object       # 👉 this avoids the Unicode error
    ).reshape(1, -1)

    # prediction
    predicted_price = int(np.exp(pipe.predict(query)[0]))

    st.title(f"The predicted price of this configuration is {predicted_price}")
