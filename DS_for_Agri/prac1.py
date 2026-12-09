# Step 1: Import required libraries

import requests
import pandas as pd
from bs4 import BeautifulSoup

# Step 2: Specify webpage URL

url = "https://agriculturedata.github.io/weather_soil_crop/"

# Step 3: Send request to webpage

response = requests.get(
    url,
    headers={"User-Agent": "Mozilla/5.0"},
    timeout=30
)

# Step 4: Check response status

if response.status_code == 200:

    # Parse webpage HTML
    soup = BeautifulSoup(response.content, "html.parser")

    # Find table body
    table_body = soup.find("tbody", {"id": "data-table"})

    if table_body is None:
        raise ValueError("Agricultural data table was not found.")

    # Create lists
    weather_data = []
    soil_data = []
    crop_yield_data = []

    # Extract table rows
    rows = table_body.find_all("tr")

    for row in rows:

        cols = row.find_all("td")

        if len(cols) >= 3:

            weather_data.append(cols[0].get_text(strip=True))
            soil_data.append(cols[1].get_text(strip=True))
            crop_yield_data.append(cols[2].get_text(strip=True))

    # Step 5: Create DataFrame

    df = pd.DataFrame({
        "Weather": weather_data,
        "Soil": soil_data,
        "Crop_Yield": crop_yield_data
    })

    # Step 6: Display extracted data

    print("Agricultural Data:")
    print(df.head(5))

else:

    print(
        "Failed to retrieve webpage. Status code:",
        response.status_code
    )

##############################################=====================================#######################
#part b


# Step 1: Import required library

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Step 2: Convert crop yield into numeric format

df["Crop_Yield"] = pd.to_numeric(
    df["Crop_Yield"],
    errors="coerce"
)

# Step 3: Handle missing values

df["Crop_Yield"] = df["Crop_Yield"].fillna(
    df["Crop_Yield"].mean()
)

# Step 4: Calculate Q1 and Q3

Q1 = df["Crop_Yield"].quantile(0.25)
Q3 = df["Crop_Yield"].quantile(0.75)

# Step 5: Calculate IQR

IQR = Q3 - Q1

# Step 6: Remove outliers

filtered_df = df[
    (df["Crop_Yield"] >= Q1 - 1.5 * IQR) &
    (df["Crop_Yield"] <= Q3 + 1.5 * IQR)
].copy()

# Step 7: Normalize crop yield

scaler = MinMaxScaler()

filtered_df["Normalized_Crop_Yield"] = (
    scaler.fit_transform(
        filtered_df[["Crop_Yield"]]
    )
)

# Step 8: Display processed data

print("Cleaned and Normalized Data:")
print(filtered_df.head())

##############################################=====================================#######################
#part c


# Step 1: Import required libraries

import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Display descriptive statistics

print("Descriptive Statistics:")
print(filtered_df.describe())

# Step 3: Plot crop yield distribution

plt.figure(figsize=(10, 6))

sns.histplot(
    filtered_df["Crop_Yield"],
    kde=True
)

plt.title("Distribution of Crop Yield")
plt.xlabel("Crop Yield (kg/hectare)")
plt.ylabel("Frequency")

plt.show()

# Step 4: Correlation analysis

numeric_df = filtered_df.select_dtypes(
    include=["number"]
)

correlation_matrix = numeric_df.corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.show()

# Step 5: Plot crop yield trend

plt.figure(figsize=(10, 6))

plt.plot(
    range(len(filtered_df)),
    filtered_df["Crop_Yield"]
)

plt.title("Crop Yield Trend")
plt.xlabel("Record Number")
plt.ylabel("Crop Yield (kg/hectare)")

plt.show()



