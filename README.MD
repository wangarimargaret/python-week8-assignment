markdown
# Iris Dataset Analysis and Visualization

This Assignment  demonstrates basic data analysis and visualization using Python libraries: `pandas`, `matplotlib`, `seaborn`, and `scikit-learn`. It explores the classic Iris dataset, which contains measurements of iris flowers from three species: *setosa*, *versicolor*, and *virginica*.

## Objectives

- Load and explore the dataset using `pandas`
- Perform basic statistical analysis
- Visualize data using various chart types
- Identify patterns and insights across species

## Tools Used

- Python 3
- pandas
- matplotlib
- seaborn
- scikit-learn

## Steps Performed

1. **Data Loading**  
   Loaded the Iris dataset using `sklearn.datasets.load_iris()` and converted it into a pandas DataFrame.

2. **Data Exploration**  
   - Displayed the first few rows  
   - Checked data types and missing values  
   - Confirmed the dataset is clean

3. **Basic Analysis**  
   - Computed summary statistics using `.describe()`  
   - Grouped data by species and calculated average measurements

4. **Visualizations**  
   - 📈 Line Chart: Petal length trend across samples  
   - 📊 Bar Chart: Average petal length per species  
   - 📉 Histogram: Distribution of sepal width  
   - 🔵 Scatter Plot: Sepal length vs petal length by species

## Key Findings

- *Setosa* has the smallest petal measurements and is clearly separable.
- *Virginica* shows the largest petal and sepal dimensions.
- *Versicolor* forms a moderate cluster between the two.
- Visualizations confirm strong feature separation across species, making the dataset ideal for classification tasks.

## How to Run

1. Clone or download this repository
2. Open the folder in VS Code
3. Run the script using:

bash
python iris_analysis.py
```

