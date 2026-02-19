import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt

st.title('Students Clustering with KMean (File Uploader)')

uploaded_file = st.file_uploader('Upload CSV file',type=['csv'])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write('Data Preview', df.head())

    numerical_columns = df.select_dtypes(include=['int','float']).columns
    x = df[numerical_columns]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    k_value = st.slider('Select K Value or Numbers of Clusters',2,6,3)

    kmeans = KMeans(n_clusters=k_value,random_state=42)
    df['Cluster'] = kmeans.fit_predict(x_scaled)

    st.write('Clustered Data Preview', df)

    # Convert dataframe to CSV string
    csv_data = df.to_csv(index=False)

    # Download button
    if st.download_button(
        label='Download Clustered Data',
        data=csv_data,
        file_name='clustered_data.csv',
        mime='text/csv' ):
        st.success('This is a success message!', icon="✅")


        


    