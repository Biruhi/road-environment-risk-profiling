## 📊 Data and Sampling Methodology

The project uses the UK Department for Transport **STATS19 road collision dataset**, covering recent collision records and associated road, junction, environmental, and traffic-condition variables.

The complete source dataset contains more than 500,000 collision records. Because the project includes repeated machine-learning training, Optuna hyperparameter optimization, and SHAP explainability analysis, using the complete dataset would substantially increase computational time.

To maintain computational efficiency while preserving the original crash-severity distribution, a **stratified random sample of 10,000 collision records** was selected.

The sampling procedure was implemented using a fixed random seed:

`random_state = 42`

The binary modeling target was defined as:

- **0 = Slight collision**
- **1 = Serious/Fatal collision**

The 10,000 observations were sampled using **stratification on the binary severity target**, ensuring that the proportion of Serious/Fatal and Slight collisions in the working dataset remained approximately consistent with the full dataset.

Conceptually:

Full STATS19 dataset (>500,000 collisions)  
↓  
Create binary crash-severity target  
↓  
Stratified random sampling by severity  
↓  
10,000-record reproducible working sample  
↓  
Data cleaning and official DfT labeling  
↓  
Machine-learning and explainability analysis

This sampling strategy was chosen primarily to reduce computational requirements associated with:

- Optuna hyperparameter optimization
- Repeated Random Forest training
- Repeated XGBoost training
- SHAP value computation
- Model evaluation and visualization

The sample was **not created by taking the first 10,000 records**. Instead, stratified random sampling was used to obtain a more representative and reproducible subset while maintaining the class distribution of the original collision data.

The project therefore prioritizes computational efficiency while retaining sufficient observations for a robust portfolio-scale machine-learning analysis.