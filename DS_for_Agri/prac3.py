import requests
from bs4 import BeautifulSoup
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Web Scraping
url = 'https://agriculturedata.github.io/weather_soil_crop/'
response = requests.get(url)

if response.status_code == 200:
    soup = BeautifulSoup(response.content, 'html.parser')
    table_body = soup.find('tbody', {'id': 'data-table'})
    weather_data = []
    soil_data = []
    crop_yield_data = []

    rows = table_body.find_all('tr')
    for row in rows:
        cols = row.find_all('td')
        if len(cols) > 0:
            weather_data.append(cols[0].text.strip())
            soil_data.append(cols[1].text.strip())
            crop_yield_data.append(cols[2].text.strip())

    df = pd.DataFrame({
        'Weather': weather_data,
        'Soil': soil_data,
        'Crop_Yield': crop_yield_data
    })
    print(df.head(5))
else:
    print(f"Failed to retrieve the webpage. Status code: {response.status_code}")

# 2. Data Cleaning and Preprocessing
df['Crop_Yield'] = pd.to_numeric(df['Crop_Yield'], errors='coerce')
df['Crop_Yield'] = df['Crop_Yield'].fillna(df['Crop_Yield'].mean())

Q1 = df['Crop_Yield'].quantile(0.25)
Q3 = df['Crop_Yield'].quantile(0.75)
IQR = Q3 - Q1

filtered_df = df[
    (df['Crop_Yield'] >= Q1 - 1.5 * IQR) &
    (df['Crop_Yield'] <= Q3 + 1.5 * IQR)
].copy()

scaler = MinMaxScaler()
filtered_df['Normalized_Crop_Yield'] = scaler.fit_transform(filtered_df[['Crop_Yield']])
print(filtered_df.head())

# 3. Exploratory Data Analysis (EDA)
print(filtered_df.describe())

plt.figure(figsize=(10, 6))
sns.histplot(filtered_df['Crop_Yield'], kde=True)
plt.title('Distribution of Crop Yield')
plt.xlabel('Crop Yield (kg/hectare)')
plt.ylabel('Frequency')
plt.show()

# Correlation analysis (only numeric columns)
numeric_df = filtered_df.select_dtypes(include=['number'])
correlation_matrix = numeric_df.corr()
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Plotting crop yield trend over time
plt.figure(figsize=(10, 6))
filtered_df['Crop_Yield'].plot()
plt.title('Crop Yield Trend Over Time')
plt.xlabel('Date')
plt.ylabel('Crop Yield (kg/hectare)')
plt.show()
