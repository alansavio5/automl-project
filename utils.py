import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from xgboost import XGBRegressor
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, ParameterGrid
from sklearn.metrics import accuracy_score, r2_score, silhouette_score
    
def data_preprocessing(df,task,target):

    # drop duplicate rows
    df = df.drop_duplicates()

    if task in ["classification","regression"]:
        x = df.drop(columns=[target])
        y = df[target]

        if task == "classification":
            le = LabelEncoder()
            y = le.fit_transform(y)
    
    else:
        x = df
        y = None

    numerical_columns = list(x.select_dtypes(include=['number']).columns)
    categorical_colummns = list(x.select_dtypes(include=['object','category']).columns)

    # numerical pipeline
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    # categorical pipeline
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # combine into one preprocessor
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, numerical_columns),
        ("cat", categorical_transformer, categorical_colummns)
    ])
    
    if task in ["classification","regression"]:
        x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.2)
        x_train = preprocessor.fit_transform(x_train)
        x_test = preprocessor.transform(x_test)

    elif task == "clustering":
        x_train, x_test, y_train, y_test = x, None, None, None
        x_train = preprocessor.fit_transform(x_train)

    return df, x_train, x_test, y_train, y_test


def model_creation_and_training(task,x_train,x_test,y_train,y_test):
    if task == "classification":
        models_and_params = {
            "Logistic Regression":(LogisticRegression(max_iter=1000, solver='liblinear'),
                                    {
                                        "C":[0.01, 0.1, 1, 10],
                                        "penalty":['l1','l2']
                                    }),
            "Random Forest":(RandomForestClassifier(random_state=42),
                             {
                                 "n_estimators":[50,100,200],
                                 "max_depth":[None, 5, 10],
                                 "min_samples_split":[2, 5, 10]
                             }),
            "SVM":(SVC(),
                   {
                       "C":[0.1,1,10],
                       "kernel":['linear','rbf','poly'],
                       "gamma":['scale','auto']
                   })
        }
    elif task == "regression":
        models_and_params = {
            "Linear Regression":(LinearRegression(),
                                 {
                                     "fit_intercept":[True,False]
                                 }),
            "Random Forest":(RandomForestRegressor(random_state=42),
                             {
                                 "n_estimators":[50,100,200],
                                 "max_depth":[None,5,10],
                                 "min_samples_split":[2,5,10]
                             }),
            "XGBoost":(XGBRegressor(random_state=42),
                       {
                           "n_estimators":[50,100,200],
                           "max_depth":[3,5,7],
                           "learning_rate":[0.01,0.1,0.2]
                       })
        }
    elif task == "clustering":
        models_and_params = {
            "K Means":(KMeans(random_state=42),
                       {
                           "n_clusters":[2,3,4,5,6],
                           "init":["k-means++","random"]
                       }),
            "DBSCAN":(DBSCAN(),
                      {
                          "eps":[0.1,0.3,0.5,0.7,1.0,1.5,2.0],
                          "min_samples":[3,5,10]
                      }),
            "Agglomerative":(AgglomerativeClustering(),
                             {
                                 "n_clusters":[2,3,4,5],
                                 "linkage":["ward","complete","average"]
                             })
        }

    best_models = {}

    for name, (model,param_grid) in models_and_params.items():
        if task in ["classification","regression"]:
            grid = GridSearchCV(
                estimator=model, param_grid=param_grid, 
                scoring="accuracy" if task=="classification" else "r2",
                n_jobs=-1, cv=5
            )

            grid.fit(x_train, y_train)

            best_models[name] = {
                "best_model" : grid.best_estimator_,
                "best_score" : grid.best_score_,
                "best_params" : grid.best_params_
            }

        elif task == "clustering":
            # manual grid search for clustering
            best_model = None
            best_params = None
            best_score = -1

            for params in ParameterGrid(param_grid):
                model.set_params(**params)
                labels = model.fit_predict(x_train)

                if len(set(labels))>1:
                    score = silhouette_score(x_train, labels)
                
                else:
                    score = -1

                if score>best_score:
                    best_model = model
                    best_score = score
                    best_params = params
                
            best_models[name] = {
                "best_model" : best_model,
                "best_score" : best_score,
                "best_params" : best_params
            }

    return best_models

def finding_best_model(best_models,task):
    best_model_name = max(best_models, key=lambda name: best_models[name]["best_score"])
    
    if task == "classification":
        result = {
            "Task" : task.upper(),
            "Best Model" : best_model_name,
            "Accuracy" : best_models[best_model_name]["best_score"]
        }

    elif task == "regression":
        result = {
            "Task" : task.upper(),
            "Best Model" : best_model_name,
            "R2 Score" : best_models[best_model_name]["best_score"]
        }

    elif task == "clustering":
        result = {
            "Task" : task.upper(),
            "Best Model" : best_model_name,
            "Silhouette Score" : best_models[best_model_name]["best_score"]
        }

    return result

def utils_main(df,task,target):
    df, x_train, x_test, y_train, y_test = data_preprocessing(df, task, target)
    best_models = model_creation_and_training(task, x_train, x_test, y_train, y_test)
    result = finding_best_model(best_models, task)

    return result
# hehehe hahaha