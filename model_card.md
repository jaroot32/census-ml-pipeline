# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model was created by Jonathan Root in December 2026 for the Udacity Machine Learning DevOps project. It is a Random Forest classifier from scikit-learn (version 1.7.2), trained with the default settings and random_state=42 so the results can be repeated. The model predicts whether a person earns more than $50K a year based on census information. Before training, the categorical columns are one-hot encoded and the salary label is converted to 0 or 1.

## Intended Use

This model is intended for learning. It was built as a class project to practice building, testing and deploying a machine learning pipeline. It may be useful to students or anyone exploring how census data can be used to predict income. It should not be used to make real decisions about people, such as hiring, lending or pay, because its accuracy differs across groups, as described in Ethical Considerations.

## Training Data

The data comes from the Census Income dataset (also called the Adult dataset), which is based on the 1994 U.S. Census and was provided with the Udacity starter code. It has 32,561 rows and 14 features, including age, workclass, education, marital status, occupation, relationship, race, sex, hours per week and native country. The label is salary, which is either "<=50K" or ">50K". About 76% of people in the data earn $50K or less, so the classes are imbalanced. The data was split at random into 80% for training (26,048 rows) and 20% for testing, using random_state=42. The eight categorical features were one-hot encoded, and the encoder and label binarizer fitted on the training data were saved for later use.

## Evaluation Data

The evaluation data is the remaining 20% of the dataset (6,513 rows), which the model did not see during training. It was processed with the same encoder and label binarizer that were fitted on the training data, so the test data was transformed in exactly the same way.

## Metrics

The model was evaluated with three metrics: precision, recall and F1 score. Precision measures how many of the people the model predicted to earn more than $50K actually do. Recall measures how many of the people who really earn more than $50K the model found. F1 is the balance between precision and recall. On the test data, the model scored a precision of 0.7391, a recall of 0.6384 and an F1 score of 0.6851.

The same metrics were also calculated for each value of every categorical feature, and the results are saved in slice_output.txt. For example, the F1 score was 0.6985 for men and 0.5995 for women, and 0.8381 for people with a master's degree compared with 0.5114 for high school graduates.

## Ethical Considerations

The dataset includes sensitive information such as race, sex, marital status and native country. The slice results show that the model does not perform equally well for all groups. It is less accurate for women than for men, mostly because it misses more women who earn more than $50K (recall of 0.51 for women compared with 0.66 for men). It is also much less accurate for people with less formal education. If the model were used for real decisions, these gaps could treat some groups unfairly. The data is also from 1994, so it reflects the income patterns and inequalities of that time rather than today.

## Caveats and Recommendations

The data is more than 30 years old, and the $50K threshold has not been adjusted for inflation, so the model should not be used to make predictions about people today. Some groups, such as some race categories and native countries, have very few examples in the test data, so their slice results are not reliable. The model uses default settings and has not been tuned. To improve it, future work could tune the hyperparameters, try other models, handle the class imbalance, and check whether removing or reducing reliance on sensitive features changes the fairness results. It should be checked for fairness again after any change.
