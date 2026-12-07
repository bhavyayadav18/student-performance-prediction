# Student Performance Prediction

A machine learning project that predicts a student's **math score** from demographic and academic features, and compares four regression models.

## Dataset
[Students Performance in Exams (Kaggle)](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams): 1,000 records, 7 features:
gender, race/ethnicity, parental level of education, lunch type, test preparation course, reading score and writing score.

## Workflow
1. Load the data and run exploratory analysis (score distributions, correlation heatmap, test preparation course vs. math score)
2. Label-encode categorical features and scale features with StandardScaler
3. Split the data 80-20 into train and test sets
4. Train Linear Regression, Decision Tree, Random Forest and SVR
5. Evaluate the models using MAE, RMSE and R² score
6. Save the best model and preprocessing objects using Joblib

## Results
| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| **Linear Regression** | 4.13 | 5.32 | **0.884** |
| Random Forest | 4.69 | 6.06 | 0.849 |
| Decision Tree | 5.99 | 7.78 | 0.751 |
| Support Vector Regressor | 5.81 | 8.62 | 0.694 |

Linear Regression gave the best results on this dataset.

### Model comparison
![Model comparison](model_comparison.png)

### Correlation between scores
![Correlation heatmap](correlation_heatmap.png)

### Score distributions
![Score distributions](score_distributions.png)

### Test preparation course vs. math score
![Prep course vs math](prep_course_vs_math.png)

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib

## Project Structure
```
student-performance-prediction/
├── student_performance_prediction.py   # main script
├── StudentsPerformance.csv             # dataset
├── model_comparison_results.csv        # evaluation results
├── best_model.pkl                      # saved best model
├── scaler.pkl                          # saved scaler
├── encoders.pkl                        # saved label encoders
├── requirements.txt                    # dependencies
└── *.png                               # generated plots
```

## How to Run
1. Clone the repository
   ```
   git clone https://github.com/bhavyayadav18/student-performance-prediction.git
   cd student-performance-prediction
   ```
2. Install the dependencies
   ```
   pip install -r requirements.txt
   ```
3. Run the script
   ```
   python student_performance_prediction.py
   ```

The script prints the model comparison and regenerates the plots and saved model files.

## Author
Chintha Bhavya Sree
[LinkedIn](https://www.linkedin.com/in/bhavya-yadav1828/) | [GitHub](https://github.com/bhavyayadav18)
