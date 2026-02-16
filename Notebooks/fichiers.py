import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import shap


chemin_data = "..//data/raw/home-credit-default-risk/"
datafr = pd.read_csv(chemin_data + "application_train.csv")

Y = datafr['TARGET'] #je choisi la variable cible
X = datafr.drop(columns = ['TARGET'])

from sklearn.model_selection import train_test_split
X_train,X_test, Y_train,Y_test = train_test_split(X,Y,test_size = 0.2, random_state = 42, stratify = Y)
X_train.info(verbose = True, show_counts = True)


col_indic = ['OWN_CAR_AGE', 'FLOORSMIN_MODE', 'NONLIVINGAPARTMENTS_MEDI', 'COMMONAREA_AVG']
for col in col_indic:
    X_train[f'info_{col}_absente'] = X_train[f'{col}'].isna().astype(int)
    X_test[f'info_{col}_absente'] = X_test[f'{col}'].isna().astype(int)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


numeric_col = X_train.select_dtypes(include =["int64","float", "int32"]).columns #je separe juste les variables numériques et categorielles
catego_col = X_train.select_dtypes(include = ["object", "category"]).columns 

imputation_num =Pipeline(steps= [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
imputation_cat = Pipeline(steps= [("imputer", SimpleImputer(strategy="constant", fill_value="inconnue")), ("onehot", OneHotEncoder(handle_unknown="ignore",sparse=False))])

preprocessus = ColumnTransformer(transformers= [("num", imputation_num, numeric_col), ("cat", imputation_cat, catego_col)], remainder="drop" )
X_train_pret = preprocessus.fit_transform(X_train)
X_test_pret = preprocessus.transform(X_test)

