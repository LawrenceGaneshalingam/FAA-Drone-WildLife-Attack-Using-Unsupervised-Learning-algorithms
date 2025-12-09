# Unsupervised Learning Project: Discovering Patterns in FAA Wildlife Strikes for Aviation Risk Mitigation

## Project Description

This project uses unsupervised machine learning to analyze the FAA Wildlife Strike Database, identifying hidden patterns in aircraft-wildlife collisions to enhance aviation safety. The goal is to uncover clusters of high-risk incidents, such as those involving flocks, specific species, or flight phases, without labeled data. Techniques include dimensionality reduction with PCA and clustering models like K-Means, DBSCAN, and Hierarchical Clustering. The analysis reveals insights like low-altitude, no-damage strikes dominating, with rarer high-risk flock events, aiding the FAA in targeted risk mitigation strategies.

Key components:

-   **Problem Solved**: Detect patterns in wildlife strikes to inform safety measures, reducing incidents at airports.
-   **ML Approach**: Unsupervised learning with PCA for reduction, followed by clustering and evaluation using silhouette and Davies-Bouldin scores.
-   **Methods Used**: Data cleaning/imputation, EDA (visualizations, correlations), preprocessing (scaling, one-hot encoding), model training/validation on train-test splits, and inference on test data.

## Requirements

-   Python 3.12+
-   Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn, scipy
-   Environment: Jupyter Notebook (recommended for interactive visualizations)
-   Hardware: GPU (e.g., NVIDIA A100) for efficient computation on large datasets (optional but used in Colab setup)

## Installation

1.  Clone the repository:

```
git clone https://github.com/yourusername/your-repo-name.git
cd your-repo-name
```

2.  Install dependencies:

```
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

3.  Download the dataset from [Kaggle FAA Wildlife Strikes](https://www.kaggle.com/datasets/faa/wildlife-strikes) and save as `wildlife-strikes.csv` in the project directory.

## Usage

1.  Open the notebook `FinalRun-Colab_UnsupDroneAttack_v5.0.ipynb` in Jupyter or Google Colab.
2.  Ensure the dataset CSV is in the working directory.
3.  Run cells sequentially:
    -   Step 1: Load data and setup.
    -   Step 2: EDA with previews, plots, and correlations.
    -   Step 3: Preprocess features (scaling, encoding).
    -   Step 4: Apply PCA for reduction.
    -   Step 5: Train and visualize clustering models.
    -   Step 6: Compare models.
    -   Step 7/8: Train-test split, validation, and inferences.
4.  Outputs include plots (e.g., dendrograms, PCA scatters) and metric tables for analysis.

Note: The notebook includes detailed comments, summaries, and reading notes for presentations (5-10 minutes).

## Data

-   Source: FAA Wildlife Strike Database (1990–present) from Kaggle.
-   Size: \~174,000 records, cleaned to 136,603 after processing.
-   Features: Temporal (year, month), numerical (height, speed, distance, species quantity, aircraft mass), categorical (operator, phase, visibility, precipitation, species), and binary damage indicators.

## Results and Analysis

-   **EDA Insights**: Most strikes occur at low altitudes/speeds near airports in clear daylight, with unknowns dominating species and conditions.
-   **Model Performance**: Hierarchical clustering outperformed (silhouette 0.538, Davies-Bouldin 0.693), generalizing well on test data (silhouette 0.753).
-   **Inferences**: Clusters reveal low-risk ground strikes vs. high-damage flock events; e.g., one K-Means cluster with species quantity \~10.5 and damage \~0.5.
-   **Learnings**: Unsupervised methods handle noisy data effectively; hierarchical suits hierarchical patterns like nested risk factors.

For full details, see notebook sections on model setups, training, and conclusions.

## Future Improvements

-   Use more PCA components or t-SNE/UMAP for higher variance capture.
-   Integrate external data (e.g., weather, migration patterns) for enriched features.
-   Experiment with ensembles or autoencoders to address imbalances.
-   Deploy as a real-time dashboard for ongoing FAA analysis.
-   Cross-validation on larger subsets for better robustness.

## Author

-   Name: Lawrence Ganeshalingam
-   Email: lawrenceganesh@gmail.com
-   GitHub: https://github.com/LawrenceGaneshalingam/FAA-Drone-WildLife-Attack-Using-Unsupervised-Learning-algorithms

## License

This project is licensed under the MIT License - see the <LICENSE> file for details.
