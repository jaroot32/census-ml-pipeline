from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
import joblib
from starter.ml.data import process_data


def train_model(X_train, y_train):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model : RandomForestClassifier
        Trained machine learning model.
    """
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and
    F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def save_model(obj, path):
    """
    Save the model to a file using joblib.

    Inputs
    ------
    obj : RandomForestClassifier
        Trained machine learning model.
    path : str
        Path to save the model.
    """
    joblib.dump(obj, path)


def load_model(path):
    """
    Load the model from a file using joblib.

    Inputs
    ------
    path : str
        Path to the saved model.
    Returns
    -------
    model : RandomForestClassifier
        Loaded machine learning model.
    """
    return joblib.load(path)


def compute_slice_metrics(df, feature, model, encoder, lb, cat_features):
    """
    Compute metrics for each slice of the data based on a categorical feature.

    Inputs
    ------
    df : pd.DataFrame
        The input data.
    feature : str
        The categorical feature to slice on.
    model : RandomForestClassifier
        Trained machine learning model.
    encoder : OneHotEncoder
        Encoder used for categorical features.
    lb : LabelBinarizer
        Label binarizer used for the target variable.
    cat_features : list
        List of categorical features.

    Returns
    -------
    slice_metrics : dict
        Dictionary containing precision, recall, and F1 score for each slice.
    """
    slice_metrics = {}
    for category in df[feature].unique():
        slice_df = df[df[feature] == category]
        X_slice, y_slice, _, _ = process_data(
            slice_df,
            categorical_features=cat_features,
            label="salary",
            training=False,
            encoder=encoder,
            lb=lb,
        )
        preds = inference(model, X_slice)
        precision, recall, fbeta = compute_model_metrics(y_slice, preds)
        slice_metrics[category] = {
            "precision": precision,
            "recall": recall,
            "fbeta": fbeta,
        }
    return slice_metrics
