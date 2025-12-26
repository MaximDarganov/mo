import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


def загрузить():
    данные = load_breast_cancer()
    X = pd.DataFrame(данные.data, columns=данные.feature_names)
    y = pd.Series(данные.target)
    return X, y


def модели():
    return {
        "ЛогРег": {
            "pipe": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=500, solver="liblinear"))]),
            "param": {"model__C": [0.1, 1, 3], "model__penalty": ["l1", "l2"]}
        },
        "SVC": {
            "pipe": Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True))]),
            "param": {"model__C": [0.5, 1, 3], "model__gamma": ["scale", "auto"], "model__kernel": ["rbf"]}
        },
        "Лес": {
            "pipe": Pipeline([("model", RandomForestClassifier(random_state=42))]),
            "param": {"model__n_estimators": [150, 250], "model__max_depth": [None, 6, 10], "model__min_samples_leaf": [1, 2]}
        },
        "Градиент": {
            "pipe": Pipeline([("model", GradientBoostingClassifier(random_state=42))]),
            "param": {"model__n_estimators": [120, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]}
        },
    }


def подобрать(X_уч, y_уч):
    лучшие = {}
    for имя, cfg in модели().items():
        поиск = GridSearchCV(cfg["pipe"], cfg["param"], cv=5, n_jobs=-1, scoring="roc_auc")
        поиск.fit(X_уч, y_уч)
        лучшие[имя] = поиск
    return лучшие


def метрики(y_ист, y_проб, y_prob):
    return {
        "accuracy": accuracy_score(y_ист, y_проб),
        "precision": precision_score(y_ист, y_проб),
        "recall": recall_score(y_ист, y_проб),
        "f1": f1_score(y_ист, y_проб),
        "roc_auc": roc_auc_score(y_ист, y_prob),
    }


def таблица_метрик(резы):
    return pd.DataFrame(резы).T.sort_values(by="roc_auc", ascending=False)


def график_roc(модель, X_тест, y_тест, заголовок):
    RocCurveDisplay.from_estimator(модель, X_тест, y_тест)
    plt.title(f"ROC: {заголовок}")
    plt.tight_layout()
    plt.show()


def график_cm(y_ист, y_проб):
    cm = confusion_matrix(y_ист, y_проб)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Предсказано")
    plt.ylabel("Истинно")
    plt.title("Матрица ошибок")
    plt.tight_layout()
    plt.show()


def важность(модель, признаки):
    if hasattr(модель, "named_steps") and "model" in модель.named_steps:
        base = модель.named_steps["model"]
        if hasattr(base, "feature_importances_"):
            имп = base.feature_importances_
            имена = признаки.columns
            топ = pd.Series(имп, index=имена).sort_values(ascending=False).head(15)
            plt.figure(figsize=(8, 5))
            sns.barplot(x=tоп.values, y=tоп.index)
            plt.title("Важность признаков (дерево)")
            plt.tight_layout()
            plt.show()
        if hasattr(base, "coef_"):
            коэф = base.coef_[0]
            if "scaler" in модель.named_steps:
                имена = признаки.columns
                топ = pd.Series(коэф, index=имена).sort_values(key=np.abs, ascending=False).head(15)
                plt.figure(figsize=(8, 5))
                sns.barplot(x=топ.values, y=топ.index)
                plt.title("Коэффициенты (линейная)")
                plt.tight_layout()
                plt.show()


def main():
    X, y = загрузить()
    X_уч, X_тест, y_уч, y_тест = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    гриды = подобрать(X_уч, y_уч)
    результаты = {}
    for имя, поиск in гриды.items():
        проб = поиск.predict(X_тест)
        prob = поиск.predict_proba(X_тест)[:, 1]
        результаты[имя] = метрики(y_тест, проб, prob) | {"best_params": поиск.best_params_}
    метки = таблица_метрик({k: {m: v for m, v in d.items() if m != "best_params"} for k, d in результаты.items()})
    print("Метрики:")
    print(метки)
    лучшая_модель = метки.index[0]
    модель = гриды[лучшая_модель]
    print("Лучшие параметры:", модель.best_params_)
    график_roc(модель, X_тест, y_тест, лучшая_модель)
    график_cm(y_тест, модель.predict(X_тест))
    важность(модель.best_estimator_, X)


if __name__ == "__main__":
    main()

