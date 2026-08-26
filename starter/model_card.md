# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This project uses a Random Forest classifier to predict whether an individual's annual income is greater than $50,000 using demographic and employment-related information from the Census Income dataset.

The model was implemented with scikit-learn. Categorical features were transformed using one-hot encoding, while the target variable was encoded using a label binarizer.

The Random Forest classifier was trained with 100 decision trees and `random_state=42` to improve reproducibility.

## Intended Use

The model is intended for educational purposes as part of a machine learning DevOps project demonstrating data preprocessing, model training, evaluation, testing, API deployment, and continuous integration and deployment.

The model should not be used for high-stakes decisions involving employment, credit, insurance, housing, immigration, healthcare, or access to public services.

## Training Data

The model was trained using the Census Income dataset.

The complete dataset contains 32,561 observations and 15 columns. The target variable is `salary`, which contains two classes:

- `<=50K`
- `>50K`

The dataset was divided into training and test sets using an 80/20 split. The split used `random_state=42` and was stratified using the `salary` target variable.

The categorical features used by the model are:

- `workclass`
- `education`
- `marital-status`
- `occupation`
- `relationship`
- `race`
- `sex`
- `native-country`

Categorical features were transformed using one-hot encoding before model training.

## Evaluation Data

Twenty percent of the Census Income dataset was reserved as the test dataset.

The test data was not used during model training. It was transformed using the same fitted categorical encoder and label binarizer created from the training data.

In addition to overall model evaluation, model performance was evaluated on slices of the `education` feature. The slice-level results are stored in `slice_output.txt`.

## Metrics

The model was evaluated using precision, recall, and F1 score.

The model achieved the following results on the test dataset:

- Precision: 0.7353
- Recall: 0.6378
- F1 score: 0.6831

Precision measures the proportion of positive predictions that are correct.

Recall measures the proportion of actual positive examples that are correctly identified by the model.

The F1 score is the harmonic mean of precision and recall and provides a balance between these two metrics.

Performance for individual education categories is reported in `slice_output.txt`.

## Ethical Considerations

The Census Income dataset contains demographic attributes including race and sex. Machine learning models trained on these attributes may reproduce or amplify biases that are present in the historical data.

Model performance may also vary across demographic groups and other population slices. A strong aggregate metric therefore does not guarantee fair performance for every subgroup.

The model predictions represent statistical associations in the training data and should not be interpreted as causal relationships between demographic characteristics and income.

This model should not be used to make consequential decisions about individuals.

## Caveats and Recommendations

This model was developed primarily as an educational demonstration of an end-to-end machine learning deployment workflow and should not be considered a production-ready decision system.

The Census Income dataset is historical and may not represent current socioeconomic conditions or populations.

The model has moderate predictive performance and does not achieve perfect precision or recall.

Before using a similar model in a real-world application, additional work should include:

- evaluating fairness and bias across demographic groups;
- investigating class imbalance;
- performing more extensive hyperparameter optimization;
- using additional validation strategies;
- evaluating additional model architectures;
- monitoring data and prediction drift;
- periodically retraining the model using more recent data; and
- carefully evaluating whether sensitive demographic variables should be included.