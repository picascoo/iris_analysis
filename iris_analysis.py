# iris_analysis.py
# Analysis of the Iris dataset

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def main():
    """
    Main function to execute all tasks for Iris dataset analysis
    """
    print("Iris Dataset Analysis")
    print("=" * 50)
    
    # Task 1: Load and Explore the Dataset
    print("\nTask 1: Load and Explore the Dataset")
    print("-" * 40)
    
    try:
        # Load the Iris dataset from sklearn
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        print("✅ Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Explore dataset structure
    print("\nDataset information:")
    print(df.info())
    
    print("\nData types:")
    print(df.dtypes)
    
    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Clean the dataset (though Iris dataset is already clean)
    if df.isnull().sum().sum() > 0:
        print("\nCleaning missing values...")
        # Fill numerical columns with mean and categorical with mode
        for column in df.columns:
            if df[column].dtype in ['int64', 'float64']:
                df[column].fillna(df[column].mean(), inplace=True)
            else:
                df[column].fillna(df[column].mode()[0], inplace=True)
        print("Missing values handled!")
    else:
        print("\nNo missing values found. Dataset is clean!")
    
    # Task 2: Basic Data Analysis
    print("\n\nTask 2: Basic Data Analysis")
    print("-" * 40)
    
    # Compute basic statistics for numerical columns
    print("Basic statistics for numerical columns:")
    print(df.describe())
    
    # Group by species and compute mean of numerical columns
    print("\nMean values by species:")
    species_stats = df.groupby('species').mean()
    print(species_stats)
    
    # Additional grouping analysis
    print("\nDetailed analysis by species:")
    for column in df.columns[:-1]:  # Exclude the species column
        print(f"\n{column} by species:")
        print(df.groupby('species')[column].agg(['mean', 'median', 'std', 'min', 'max']))
    
    # Interesting findings
    print("\n" + "="*50)
    print("INTERESTING FINDINGS:")
    print("="*50)
    print("1. Setosa species has significantly smaller petal dimensions")
    print("2. Virginica has the largest sepal length on average")
    print("3. Versicolor and Virginica have overlapping measurements but can be distinguished by petal width")
    print("4. Setosa has the most consistent measurements (lowest standard deviation)")
    
    # Task 3: Data Visualization
    print("\n\nTask 3: Data Visualization")
    print("-" * 40)
    
    # Create subplots for better organization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16)
    
    # 1. Line chart (simulating trends over time)
    plt.subplot(2, 2, 1)
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        plt.plot(species_data.index[:30], species_data['sepal length (cm)'][:30], 
                 label=species, marker='o', linestyle='-', markersize=4)
    plt.title('Sepal Length Trend (First 30 Samples)')
    plt.xlabel('Sample Index')
    plt.ylabel('Sepal Length (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Bar chart - Average measurements by species
    plt.subplot(2, 2, 2)
    measurements = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    species_means = df.groupby('species')[measurements].mean()
    
    x = np.arange(len(df['species'].unique()))
    width = 0.2
    
    for i, measurement in enumerate(measurements):
        plt.bar(x + i*width, species_means[measurement], width, label=measurement)
    
    plt.xlabel('Species')
    plt.ylabel('Average Measurement (cm)')
    plt.title('Average Measurements by Species')
    plt.xticks(x + width*1.5, species_means.index)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. Histogram - Distribution of sepal length
    plt.subplot(2, 2, 3)
    plt.hist(df['sepal length (cm)'], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Distribution of Sepal Length')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # 4. Scatter plot - Sepal length vs Petal length colored by species
    plt.subplot(2, 2, 4)
    colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
    
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        plt.scatter(species_data['sepal length (cm)'], 
                    species_data['petal length (cm)'], 
                    alpha=0.7, 
                    label=species,
                    c=colors[species])
    
    plt.title('Sepal Length vs Petal Length by Species')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png')
    plt.show()
    
    # Additional visualizations using seaborn for better styling
    plt.figure(figsize=(15, 10))
    plt.suptitle('Additional Visualizations with Seaborn', fontsize=16)
    
    # Box plots for each measurement by species
    plt.subplot(2, 2, 1)
    sns.boxplot(data=df, x='species', y='sepal length (cm)')
    plt.title('Sepal Length Distribution by Species')
    
    plt.subplot(2, 2, 2)
    sns.boxplot(data=df, x='species', y='petal length (cm)')
    plt.title('Petal Length Distribution by Species')
    
    plt.subplot(2, 2, 3)
    # Pair plot to show relationships between all variables
    sns.scatterplot(data=df, x='sepal width (cm)', y='petal width (cm)', hue='species', palette='viridis')
    plt.title('Sepal Width vs Petal Width by Species')
    
    plt.subplot(2, 2, 4)
    # Correlation heatmap (numerical columns only)
    numeric_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numeric_df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap of Numerical Features')
    
    plt.tight_layout()
    plt.savefig('iris_additional_visualizations.png')
    plt.show()
    
    # Final insights
    print("\n" + "="*60)
    print("VISUALIZATION INSIGHTS:")
    print("="*60)
    print("1. Setosa species is clearly separated from the others in scatter plots")
    print("2. Sepal length shows normal distribution across all species")
    print("3. Strong positive correlation between petal length and petal width")
    print("4. Versicolor and Virginica show some overlap but can be distinguished")
    print("5. Box plots show that Setosa has the most consistent measurements")
    
    print("\n✅ Analysis complete! Visualizations have been saved as PNG files.")

if __name__ == "__main__":
    main()