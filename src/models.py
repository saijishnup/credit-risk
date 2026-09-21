"""Model definitions shared across the training notebook (and reusable by
any future retraining script). Not imported by app.py — app.py only loads
already-trained artifacts, it never constructs models."""
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def make_pipeline(model, scale=True):
    """Scaler + model wrapper. No internal imputer — callers must pass
    already-imputed data (imputation happens once, upstream)."""
    steps = []
    if scale:
        steps.append(('scaler', StandardScaler()))
    steps.append(('model', model))
    return Pipeline(steps)


def build_models(seed: int) -> dict:
    """Returns the dict of {name: sklearn-Pipeline} used for training."""
    return {
        'Logistic Regression': make_pipeline(
            LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', random_state=seed),
            scale=True
        ),
        'Extra Trees': make_pipeline(
            ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_leaf=10,
                                  n_jobs=-1, random_state=seed),
            scale=False
        ),
        'Random Forest': make_pipeline(
            RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=20,
                                    n_jobs=-1, random_state=seed),
            scale=False
        ),
        'XGBoost': make_pipeline(
            XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8,
                          eval_metric='auc', n_jobs=-1, random_state=seed, verbosity=0),
            scale=False
        ),
        'LightGBM': make_pipeline(
            LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                           num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                           n_jobs=-1, random_state=seed, verbosity=-1),
            scale=False
        ),
        'Neural Network': make_pipeline(
            MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation='relu', solver='adam',
                          alpha=0.001, learning_rate='adaptive', max_iter=300, batch_size=512,
                          early_stopping=True, validation_fraction=0.1, random_state=seed),
            scale=True
        ),
    }
