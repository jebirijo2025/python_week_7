#  Analyzing Data with Pandas and Visualizing Results with Matplotlib

# --- Import libraries ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

#  Task 1: Load and Explore the Dataset
try:
    # Load iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame

    print(" Dataset loaded successfully!\n")
    print("First 5 rows:")
    print(df.head())

    # Display data info
    print("\n Dataset Info:")
    print(df.info())

    # Check for missing values
    print("\n Missing values per column:")
    print(df.isnull().sum())

    # Clean data (if any missing values)
    df = df.dropna()

except FileNotFoundError:
    print(" CSV file not found. Please check the file path.")
except Exception as e:
    print(" An error occurred while loading the dataset:", e)

# Task 2: Basic Data Analysis
print("\n Basic Statistics:")
print(df.describe())

# Group by species and calculate mean of numeric features
grouped = df.groupby('target').mean()
print("\n Mean values grouped by species:")
print(grouped)

# Optional: Rename target numbers to species names
df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

#  Task 3: Data Visualization
plt.style.use("seaborn-v0_8")

# 1️ Line chart (Example: sepal length trend)
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='teal')
plt.title("Sepal Length Trend Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.grid(True)
plt.show()

# 2️ Bar chart (Average petal length per species)
plt.figure(figsize=(7,5))
sns.barplot(x='species', y='petal length (cm)', data=df, palette='viridis')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3️ Histogram (Distribution of sepal width)
plt.figure(figsize=(7,5))
plt.hist(df['sepal width (cm)'], bins=15, color='orange', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️ Scatter Plot (Relationship between Sepal Length and Petal Length)
plt.figure(figsize=(7,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, s=80)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()

#  Observations
print("\n Observations:")
print("- Setosa has shorter petal lengths compared to other species.")
print("- Virginica generally has the longest petals and sepals.")
print("- Sepal length and petal length show a positive correlation.")