# Binary Prediction of Poisonous Mushrooms

This project uses machine learning to predict whether a mushroom is edible or poisonous using the [Binary Prediction of Poisonous Mushrooms Kaggle dataset](https://www.kaggle.com/competitions/playground-series-s4e8).

## Overview

The goal of this project is to determine whether a mushroom is edible or poisonous based on its physical characteristics. This problem is approached as a binary classification task. Three machine learning models were trained and compared: Logistic Regression, Decision Tree, and Random Forest.

Random Forest performed the best, achieving a testing accuracy of 99.18% and a Matthews Correlation Coefficient (MCC) of 0.983464.

## Summary of Work Done

### Data

The dataset comes from the Kaggle Playground Series, Season 4, Episode 8.

- Original training dataset: 3,116,945 rows and 22 columns
- Original testing dataset: 2,077,964 rows and 21 columns
- Number of original input features: 20
- Target variable: class
- Numerical features: 3
- Categorical input features: 17

The numerical features include cap diameter, stem height, and stem width. Some categorical features include cap shape, cap color, gill color, habitat, and season.

The target variable contains two classes:

- e = edible
- p = poisonous

Since the original dataset was large, a random sample of 100,000 observations was selected to reduce computation time. The sample was divided into 60,000 training observations, 20,000 validation observations, and 20,000 testing observations.

### Preprocessing / Clean Up

Before training the models, I checked the dataset for missing values, duplicate rows, and inconsistent categories.

No duplicate rows were found, even after excluding the ID column. Several features contained a large percentage of missing values, especially veil-type, stem-root, veil-color, and spore-print-color.

The following preprocessing steps were performed:

- Selected a random sample of 100,000 rows.
- Removed the ID column because it was not useful for prediction.
- Replaced invalid categories in has-ring and does-bruise-or-bleed with missing values.
- Filled missing categorical values with "Unknown."
- Used training medians to handle any missing numerical values.
- Encoded edible as 0 and poisonous as 1.
- Used a 60/20/20 stratified training, validation, and testing split with a random state of 42.
- Applied one-hot encoding to categorical features.
- Used StandardScaler for Logistic Regression.

After one-hot encoding, the training, validation, and testing sets each contained 202 input features and no remaining missing values. The validation and testing columns were aligned with the training columns.

### Data Visualization

Several visualizations were created to better understand the dataset.

**Class Distribution**

The dataset contains approximately 54.71% poisonous mushrooms and 45.29% edible mushrooms. Although poisonous mushrooms are slightly more common, the two classes are relatively balanced.

**Missing Values**

The missing values chart shows that several features have a high percentage of missing information. Veil-type has the highest percentage at approximately 94.88%.

<img width="818" height="445" alt="Screenshot 2026-12-08 at 3 59 22 PM" src="https://github.com/user-attachments/assets/db18c3a0-c558-489d-8459-8b8fbb10eec0" />


**Numerical Feature Distributions**

Histograms were created for cap diameter, stem height, and stem width. The distributions are right-skewed, meaning most mushrooms have smaller measurements, while fewer mushrooms have extremely large measurements.

<img width="632" height="380" alt="Screenshot 2026-12-08 at 4 02 51 PM" src="https://github.com/user-attachments/assets/e2bfdf6b-5d8f-4339-9233-785f91dcd52d" />
<img width="624" height="385" alt="Screenshot 2026-12-08 at 4 03 40 PM" src="https://github.com/user-attachments/assets/3253217d-3263-41fd-ad93-40b289ef90e6" />
<img width="637" height="375" alt="Screenshot 2026-12-08 at 4 03 28 PM" src="https://github.com/user-attachments/assets/2b5a2915-d91a-4ba0-8a08-3ded618bde34" />


**Correlation Heatmap**

Cap diameter and stem width have the strongest positive correlation of 0.75. Stem height has a weaker positive correlation of approximately 0.36 with both features.

The average numerical measurements also showed that edible mushrooms generally had larger cap diameters and wider stems than poisonous mushrooms in this dataset.

<img width="526" height="432" alt="Screenshot 2026-12-08 at 4 05 07 PM" src="https://github.com/user-attachments/assets/ac8f3a02-0bb9-4d5b-b857-d76fff5bca10" />


### Problem Formulation

This project is a supervised machine learning problem involving binary classification.

**Input:** Physical and environmental characteristics of mushrooms.

**Output:** A prediction of whether the mushroom is edible (0) or poisonous (1).

Three classification models were selected:

- **Logistic Regression:** Used as a simple starting model to evaluate classification performance.
- **Decision Tree:** Selected because it can capture nonlinear relationships and interactions between features.
- **Random Forest:** Selected because combining multiple decision trees can improve prediction accuracy and reduce overfitting compared to a single decision tree.

The Logistic Regression model used a maximum of 1,000 iterations. Decision Tree used a random state of 42, while Random Forest used 100 trees and a random state of 42.

### Training

The models were trained using Python in a Kaggle Notebook. The data was divided into 60% training, 20% validation, and 20% testing using stratified sampling to maintain similar class proportions. The current notebook creates a validation set but does not use it for model selection or tuning. Model performance is calculated on the testing set.

Logistic Regression was trained using standardized data, while Decision Tree and Random Forest were trained using the unscaled encoded data.

One challenge was the large size of the original dataset. To make training more manageable, I used a random sample of 100,000 observations. Missing values and inconsistent categories were also addressed before model training.

### Performance Comparison

The models were evaluated using accuracy, precision, recall, F1-score, Matthews Correlation Coefficient (MCC), and confusion matrices.

Accuracy measures the proportion of correctly classified observations. MCC measures classification performance by considering all four outcomes of the confusion matrix.

| Model | Training Accuracy | Testing Accuracy | MCC |
|---|---:|---:|---:|
| Logistic Regression | 85.24% | 85.085% | 0.699552 |
| Decision Tree | 100.00% | 97.88% | 0.957218 |
| Random Forest | 99.9967% | 99.18% | 0.983464 |

Random Forest achieved the highest testing accuracy and MCC. Decision Tree also performed well but showed signs of overfitting, with 100% training accuracy and 97.88% testing accuracy.

Logistic Regression had the lowest accuracy, suggesting that the relationships between mushroom characteristics and their classes may be more complex than a linear model can capture.

Confusion matrices were created to compare correct and incorrect predictions. A feature importance chart was also created to identify the ten most important encoded features used by Random Forest.

### Conclusions

Random Forest performed best, followed by Decision Tree and Logistic Regression. This suggests that tree-based models may be more effective at capturing relationships between mushroom characteristics and their classification. Since the models were compared on the testing set, a separate evaluation would be needed to independently confirm the selected model's performance.

Overall, the project demonstrated how data cleaning, preprocessing, visualization, and machine learning can be used to solve a binary classification problem.

Although the models achieved high accuracy on this dataset, they should not be used to determine whether real wild mushrooms are safe to eat.

### Future Work

Future improvements could include training on a larger sample, using the validation set to tune model hyperparameters, and testing additional classification models such as XGBoost. It would also be useful to investigate how removing features with high percentages of missing values affects model performance.

## How to Reproduce Results

### Overview of Files in Repository

- `README.md`: Contains the project overview, methodology, results, and conclusions.
- `mushroom-project (2).ipynb`: Contains the complete Python code for data exploration, preprocessing, visualization, model training, and evaluation.

### Software Setup

The project was completed using Python in Kaggle Notebooks.

The following libraries are required:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

These libraries are available in the Kaggle Notebook environment.

### Data

The dataset can be downloaded from:

https://www.kaggle.com/competitions/playground-series-s4e8/data

### Training

1. Open the latest notebook, mushroom-project (2).ipynb, in Kaggle.
2. Add the Binary Prediction of Poisonous Mushrooms competition dataset.
3. Make sure the dataset path matches the path in the notebook.
4. Run all cells in order.
5. The notebook will clean the data, create visualizations, and train the three classification models.

### Performance Evaluation

After training, the notebook calculates accuracy, MCC, precision, recall, and F1-score. It also generates confusion matrices, a model comparison chart, and a Random Forest feature importance chart.

## Citations

Kaggle. (2024). *Binary prediction of poisonous mushrooms: Playground Series, Season 4, Episode 8.* https://www.kaggle.com/competitions/playground-series-s4e8

Scikit-learn. *Scikit-learn documentation.* https://scikit-learn.org/stable/
