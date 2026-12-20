# Analysis and Prediction of Student Academic Performance Using Machine Learning

## Project Overview

This project analyses student academic performance and develops machine learning classification models to predict students' grade categories using demographic, academic, and family-support factors.

The project applies data preprocessing, exploratory data analysis (EDA), machine learning, model evaluation, hyperparameter tuning, and feature importance analysis using Python.

## Objectives

- Prepare and preprocess the student performance dataset.
- Explore patterns and relationships among student-related factors.
- Develop and compare different machine learning classification models.
- Improve model performance through hyperparameter tuning.
- Identify the most important features influencing model predictions.

## Dataset

**Dataset:** Students Performance Dataset  
**Source:** [Kaggle – Students Performance Dataset](https://www.kaggle.com/datasets/rabieelkharoua/students-performance-dataset)

- Total records: 2,392 students
- Total columns: 15
- Target variable: `GradeClass`
- Input features: 12 attributes

The `StudentID` column was excluded because it is an identifier, while `GPA` was excluded to avoid potential target leakage.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Workflow

1. **Data Loading and Inspection** – Loaded the dataset and examined its structure, data types and statistical summaries.
2. **Data Cleaning and Preparation** – Checked missing values and duplicate records, validated data and selected relevant features.
3. **Exploratory Data Analysis** – Analysed grade distribution and relationships between study time, absences, parental support and GPA.
4. **Dataset Splitting** – Divided the data into 80% training and 20% testing sets using stratified splitting.
5. **Model Development** – Developed and compared four classification models.
6. **Hyperparameter Tuning** – Used GridSearchCV with 5-fold cross-validation to optimize the Random Forest model.
7. **Model Evaluation** – Evaluated the models using accuracy, precision, recall, F1-score and a confusion matrix.
8. **Feature Importance** – Identified the most influential features used by the selected model.

## Machine Learning Models

The following classification models were implemented:

- Random Forest Classifier
- Decision Tree Classifier with balanced class weights
- Class-Weighted Random Forest
- Tuned Random Forest Classifier

GridSearchCV tested 108 parameter combinations using 5-fold cross-validation. The best parameters included 300 estimators, a maximum depth of 20, a minimum split of 2 and a minimum leaf size of 1.

## Model Results

| Model | Accuracy |
|---|---:|
| Random Forest | 71.40% |
| Decision Tree | 57.41% |
| Class-Weighted Random Forest | 67.22% |
| Tuned Random Forest | 71.40% |

The Tuned Random Forest achieved the highest macro F1-score of **0.55** and an accuracy of **71.40%**.

## Key Findings

- Absences were the most important predictive feature, contributing 44.38% of the model's feature importance.
- Weekly study time was the second most important feature, contributing 17.05%.
- Together, these two features accounted for 61.43% of the feature importance.
- Students with higher parental support generally had higher average GPA in the exploratory analysis.
- The model performed better for the majority grade category than for some minority categories.

Feature importance represents the model's use of features for prediction and does not establish causation.

## Repository Structure

```text
Student-Academic-Performance-Analysis/
│
├── Student_Performance_Analysis.ipynb
├── Student_performance_data.csv
├── outputs/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── classification_report.csv
│   └── confusion_matrix.csv
│
└── README.md
```

## How to Run the Project

1. Clone or download this repository.
2. Install Python and Jupyter Notebook.
3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

4. Open the `Student_Performance_Analysis.ipynb` notebook.
5. Run the notebook cells in order to reproduce the data analysis, model training and evaluation.

## Limitations and Future Improvements

The dataset contains an imbalanced distribution of grade categories, which affects prediction performance for some minority classes. Future improvements could include advanced class-balancing techniques, testing additional classification algorithms and evaluating the models using other student datasets.

## Author

**M. H. R. Perera**

BSc (Hons) in Software Engineering  
COM4303 – Data Science

## References

- [Students Performance Dataset – Kaggle](https://www.kaggle.com/datasets/rabieelkharoua/students-performance-dataset)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
