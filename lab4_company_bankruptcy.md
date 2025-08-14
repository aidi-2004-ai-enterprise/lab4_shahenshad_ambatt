
# Shahenshad Ambatt - 100908248
# Lab 4 – Company Bankruptcy Prediction (Binary Classification)

## 1. Choosing the Initial Models
- Logistic Regression as benchmark (easy to explain + good baseline).
- Random Forest and XGBoost for better handling of non-linear patterns.
- Trees handle large feature sets and correlations better than linear models.
- Wanted mix of simple + advanced so we can compare fairness and accuracy.

## 2. Data Preprocessing
- No missing values → skip imputation step.
- Scale data only for Logistic Regression (StandardScaler).
- Tree models don’t need scaling, so keep original values for them.
- Keep all numeric values; no encoding needed since no categoricals.

## 3. Handling Class Imbalance
- 96.77% not bankrupt vs 3.23% bankrupt → serious imbalance.
- Logistic Regression → use `class_weight="balanced"`.
- Random Forest & XGBoost → use SMOTE on training folds only.
- Always use stratified split so both classes are represented in train/test.

## 4. Outlier Detection and Treatment
- Found extreme values in many financial ratios.
- These are likely real risky cases, so keep them in dataset.
- Only remove if it’s obviously data entry error.
- Will monitor impact during model training.

## 5. Addressing Sampling Bias Across Train/Test
- Will calculate PSI between train/test sets after splitting.
- PSI helps catch distribution shifts that can hurt model performance.
- Flag anything >0.25 as potential drift issue.
- If big drift shows up, we’ll try stratified resampling.

## 6. Data Normalization
- Use StandardScaler for Logistic Regression to improve convergence.
- Tree models don’t need normalization (splits are value-based).
- Keep preprocessing consistent for all folds.
- No MinMaxScaler since no model here requires it.

## 7. Testing for Normality
- Normality isn’t critical for chosen models.
- Logistic Regression is fine without perfect normal distribution.
- Will keep skewed data as-is to retain signal.
- No transformations unless a feature is extreme and hurting results.

## 8. Dimensionality Reduction (PCA)
- Skipping PCA since tree models don’t need it.
- We’ll control feature count using correlation filter instead.
- PCA can make features harder to interpret.
- Keeping original features is better for SHAP explanations.

## 9. Feature Engineering Choices
- No extra features added — dataset already has rich ratios.
- Focus is on cleaning and selecting from existing data.
- Adding features could cause noise in this project.
- We’ll let model importance guide what to keep.

## 10. Testing and Addressing Multicollinearity
- Check correlation matrix and drop one of any pair with |corr| ≥ 0.9.
- This reduces redundancy and improves model stability.
- Trees are less affected, but Logistic Regression benefits.
- Do filtering before train/test split to avoid leakage.

## 11. Feature Selection Methods
- First filter: drop high-correlation duplicates.
- Then use XGBoost feature importance to pick top ~30–50 features.
- This keeps training fast and avoids overfitting.
- Simple and reproducible.

## 12. Hyperparameter Tuning Methods
- Use RandomizedSearchCV for speed over full grid search.
- 25 iterations, 5-fold StratifiedKFold, fixed random_state.
- Balances performance and runtime.
- Same method for all three models.

## 13. Cross-Validation Strategy
- StratifiedKFold with n_splits=5, shuffle=True.
- Maintains class ratio in each fold.
- Reduces variance in evaluation results.
- Same strategy across all models for fairness.

## 14. Evaluation Metrics Selection
- Primary: ROC-AUC (good for imbalanced data).
- Also track: F1 score (minority), PR-AUC, Brier score.
- Use predict_proba for probability-based metrics.
- Compare both train and test scores to check over/underfitting.

## 15. Evaluating Drift and Model Degradation
- Calculate PSI for top features between train and test.
- PSI > 0.25 means big shift → potential retraining needed.
- PSI is easy to run and interpret.
- Helps prepare model for deployment stability.

## 16. Interpreting Model Results and Explainability
- Use SHAP TreeExplainer for best model (likely XGBoost).
- SHAP gives both global (bar) and local (beeswarm) insights.
- Great for explaining to non-technical stakeholders.
- Useful for regulatory reasons in finance.
