# Traffic Demand Prediction

Built a strong regression model to predict hourly traffic demand at different geohashes. We used a combination of tree-based models (LightGBM, XGBoost, and CatBoost) along with a simple meta-learner (Ridge Regression) to create a stacked ensemble. Below is our approach to solving the problem.

## 1. Data Understanding & EDA

**Train shape:** (77,299, 11)  
**Test shape:** (41,778, 10)

The target variable, Demand, was highly right-skewed, with many low values and a few high-demand peaks. We experimented with a log1p transformation, but the final models performed well on the raw target values with predictions clipped at zero.

<img src="images/median_demand.png" width="600">
<img src="images/distribution.png" width="600">
<img src="images/heatmap.png" width="600">

### Key Features

- **geohash:** Categorical location identifier (high cardinality, ~1,249 unique values)
- **day:** Only values 48 and 49
- **timestamp:** Time of day (00:00 to 23:45, 96 intervals)
- **Categorical:** RoadType, NumberofLanes, LargeVehicles, Landmarks, Weather
- **Numeric:** Temperature (with significant missing values)

Performed basic exploratory data analysis, including histograms, boxplots, value counts, and missing value analysis. Missing values were observed primarily in RoadType, Temperature, and Weather.

---

## 2. Feature Engineering

Traffic demand is inherently a spatio-temporal problem. It depends on location, time of day, road infrastructure, weather conditions, and surrounding landmarks. Therefore, we engineered features that capture these relationships more effectively than the raw data alone.

### Missing Value Handling

Before feature creation, handled missing values to ensure consistency across training and test data.

- Categorical features (RoadType, LargeVehicles, Landmarks, Weather) were filled with an "Unknown" category.
- Missing values in Temperature were imputed using the median temperature from the dataset.

### Time-Based Features

Traffic demand follows strong temporal patterns, such as morning rush hours, office hours, evening peaks, and low nighttime activity.

From the timestamp, we extracted:

- hour and minute
- is_rush_hour – identifies common peak traffic hours (7–9 AM and 5–7 PM)
- is_night – indicates late-night and early-morning periods
- time_of_day – groups hours into broader categories representing different parts of the day

To capture the cyclical nature of time, we created:

- hour_sin
- hour_cos

These cyclic encodings ensure that hours such as 23:00 and 00:00 are treated as temporally close rather than numerically distant.

### Geographical Features

The geohash represents geographical location, which plays a major role in determining traffic demand.

To capture location-specific traffic behavior,

- geo_hour – an interaction feature combining geohash and hour, allowing the model to learn location-specific traffic patterns at different times of the day.

Generated aggregated statistics for each geohash using the training data:

- geo_mean
- geo_median
- geo_std
- geo_count

These features provide information about the historical demand distribution of each location and proved highly informative for prediction.

### Weather and Environmental Features

Weather conditions can significantly influence travel behavior and traffic patterns.


- temp_bin – groups temperature values into discrete ranges
- weather_temp – an interaction feature combining weather conditions and temperature ranges

This allows the model to learn how different weather conditions affect demand under varying temperature levels.

### Road Infrastructure Features

Road characteristics directly affect traffic capacity and vehicle movement.

used:

- RoadType
- NumberofLanes
- LargeVehicles
- Landmarks

Additionally, engineered:

- road_capacity – a composite feature based on the number of lanes and whether large vehicles are allowed on the road.

To make binary information easier for certain models to learn, we also created:

- LargeVehicles_num
- Landmarks_num

### Target Processing

Since traffic demand cannot be negative, final model predictions were clipped to the range [0, ∞) before submission.

---

## 3. Modeling Strategy

### Base Models

We used three gradient boosting models as base learners:

- **LightGBM**: A gradient boosting framework that builds decision trees sequentially, where each new tree focuses on correcting the errors made by the previous trees. It uses a leaf-wise tree growth strategy, which allows it to learn complex patterns efficiently while maintaining fast training speed and low memory usage. LightGBM is particularly well-suited for large-scale structured/tabular datasets and often delivers strong predictive performance with relatively short training times.

- **XGBoost**: An advanced gradient boosting algorithm that builds trees one after another, with each new tree learning from the residual errors of the existing ensemble. In simple terms, it continuously tries to improve the mistakes made by previous trees, allowing the model to capture increasingly complex relationships in the data. XGBoost includes built-in regularization techniques that help prevent overfitting, making it known for strong generalization performance. It is widely used in machine learning competitions and real-world tabular data problems due to its balance of accuracy, flexibility, and robustness.

- **CatBoost**: A gradient boosting algorithm specifically designed to handle categorical features effectively. Unlike many other models that require extensive preprocessing and encoding of categorical variables, CatBoost can process them more naturally using its ordered boosting and target statistics techniques. This reduces the risk of information leakage and often improves performance on datasets with many categorical attributes. It is particularly useful when categorical variables play a significant role in predicting the target variable.

Each model captures different patterns in the data. While all three are based on gradient boosting, they differ in their tree-building strategies, categorical feature handling, and regularization techniques. Combining them helps reduce model-specific bias and improves overall robustness and generalization.

### Cross Validation

We trained each model using 5-Fold Cross Validation and generated Out-of-Fold (OOF) predictions.

### Stacking Ensemble

- Collected OOF predictions from LightGBM, XGBoost, and CatBoost
- Used these predictions as inputs to a Ridge Regression meta-model
- Generated final predictions using the stacked ensemble

The Ridge meta-model assigned approximate weights of:

- LightGBM: 0.82
- XGBoost: 0.07
- CatBoost: 0.15

### Hyperparameter Tuning

We used reasonable baseline parameters along with manual tuning of:

- Learning rate
- Number of leaves
- Maximum depth
- Regularization-related parameters

Additionally, we used Optuna for hyperparameter optimization of LightGBM, which required a significant amount of computation time.

### Evaluation Metrics

We evaluated model performance using:

- RMSE (Root Mean Squared Error)
- R² Score

---
## 4. Model Performance

We evaluated the model using 5-Fold Cross Validation. Each fold trained three base models (LightGBM, XGBoost, and CatBoost), and their performance was measured using the R² score.

### Overall Performance

- **LightGBM Mean R²:** 94.20
- **XGBoost Mean R²:** 93.97
- **CatBoost Mean R²:** 93.93
- **Simple Average OOF Score:** 94.15

## 5. Tools & Libraries Used

- Python (Google Colab)
- pandas, numpy for data processing
- matplotlib, seaborn for EDA and visualization
- scikit-learn (LabelEncoder, Ridge Regression, KFold, evaluation metrics)
- LightGBM, XGBoost, CatBoost for modeling
- SHAP for feature importance analysis

