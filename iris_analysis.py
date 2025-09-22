# Step 1: Import necessary libraries
import pandas as pd                      # For data manipulation and analysis
from sklearn.datasets import load_iris   # To load the built-in Iris dataset

# Step 2: Load the Iris dataset
iris = load_iris()  # Returns a dictionary-like object with data and metadata

# Step 3: Convert the dataset into a pandas DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)  # Create DataFrame with feature names
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)  # Add species as a categorical column

# Step 4: Display the first few rows of the dataset
print("First 5 rows of the dataset:")
print(df.head())  # Helps inspect the structure and values

# Step 5: Check data types and missing values
print("\nData types:")
print(df.dtypes)  # Shows the type of each column (float, category, etc.)

print("\nMissing values:")
print(df.isnull().sum())  # Checks for any missing (null) values in the dataset

# Step 6: Compute basic statistics for numerical columns
print("\nBasic statistics:")
print(df.describe())  # Includes count, mean, std dev, min, max, and quartiles

# Step 7: Group data by species and compute average measurements
print("\nAverage measurements per species:")
grouped_means = df.groupby('species').mean()  # Calculates mean for each feature per species
print(grouped_means)

# Step 8: Print observations for each species
for species in grouped_means.index:
    print(f"\n{species.capitalize()} average measurements:")
    print(grouped_means.loc[species])  # Prints the mean values for each species

# Step 9: Line chart - Petal length trend by species
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")  # Sets a clean background style for plots

plt.figure(figsize=(10, 6))  # Set figure size

# Plot petal length for each species across sample index
for species in df['species'].unique():
    species_data = df[df['species'] == species]  # Filter data by species
    plt.plot(
        species_data.index,
        species_data['petal length (cm)'],
        label=species,
        linewidth=2  # Thicker lines for visibility
    )

# Customize the plot
plt.title('Petal Length Trend by Species', fontsize=14)
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.legend(title='Species')  # Add legend with title
plt.grid(True)  # Add grid lines
plt.tight_layout()  # Adjust layout to prevent clipping

plt.show()  # Display the plot

# Step 10: Bar chart - Average petal length per species
avg_petal_length = df.groupby('species')['petal length (cm)'].mean().reset_index()  # Prepare data for bar chart

plt.figure(figsize=(8, 5))
sns.barplot(
    x='species',
    y='petal length (cm)',
    data=avg_petal_length,
    palette='pastel'  # Soft color palette
)

plt.title('Average Petal Length per Species', fontsize=14)
plt.xlabel('Species', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.grid(axis='y')  # Grid only on y-axis
plt.tight_layout()
plt.show()

# Step 11: Histogram - Distribution of sepal width
plt.figure(figsize=(8, 5))
sns.histplot(
    df['sepal width (cm)'],  # Column to plot
    bins=20,                 # Number of bins (bars)
    kde=True,                # Add smooth density curve
    color='skyblue'          # Bar color
)

plt.title('Distribution of Sepal Width', fontsize=14)
plt.xlabel('Sepal Width (cm)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 12: Scatter plot - Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x='sepal length (cm)',
    y='petal length (cm)',
    hue='species',       # Color points by species
    data=df,
    palette='deep',      # Rich color palette
    s=70,                # Size of points
    edgecolor='black'    # Outline for better visibility
)

plt.title('Sepal Length vs Petal Length by Species', fontsize=14)
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.legend(title='Species')
plt.grid(True)
plt.tight_layout()
plt.show()

# Final Observations - Summary of findings
print("\nSummary:")
print("Setosa has the smallest petal measurements and is clearly separable.")
print("Virginica shows the largest petal and sepal dimensions.")
print("Versicolor sits in between, forming a moderate cluster.")
print("Visualizations confirm strong feature separation across species.")