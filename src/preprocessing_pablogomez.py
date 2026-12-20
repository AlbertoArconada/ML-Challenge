import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

SEED = 42
SPEND_COLS = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
NAME = "pablogomez"

def prepare (df, rules =False):
    df = df.copy()
    df['Group'] = df['PassengerId'].str.split('_').str[0]
    parts = df['Cabin'].str.split('/', expand=True)
    df['Deck'] = parts[0]
    df['CabinNum'] = pd.to_numeric(parts[1], errors='coerce')
    df['Side'] = parts[2]

    for cols in ['CryoSleep', 'VIP']:
        df[cols] = df[cols].map({True: 'True', False: 'False', 'True': 'True', 'False': 'False'})

    if rules:
        spends = df[SPEND_COLS].sum(axis=1) > 0
        df.loc[df['CryoSleep'].isna() & spends, 'CryoSleep'] = 'False'
        asleep = df['CryoSleep'] == 'True'
        df.loc[asleep, SPEND_COLS] = df.loc[asleep, SPEND_COLS].fillna(0)
        deck_planet = {'A': 'Europa', 'B': 'Europa', 'C': 'Europa', 'T': 'Europa', 'G': 'Earth'}
        df['HomePlanet'] = df['HomePlanet'].fillna(df['Deck'].map(deck_planet))
        for cols in SPEND_COLS:
            df[cols] = df[cols].fillna(df.groupby("Group")[cols].transform("first"))
        
    df["GroupSize"] = df.groupby("Group")["Group"].transform("size")
    df["Alone"] = (df["GroupSize"] == 1).astype(int)
    df["TotalSpend"] = df[SPEND_COLS].sum(axis=1)
    df["NoSpend"] = (df["TotalSpend"] == 0).astype(int)
    df["AgeGroup"] = pd.cut(df["Age"], [-1, 12, 18, 30, 50, 120], labels=["nino", "adolescente", "joven", "adulto", "mayor"]).astype(object)
    return df

def make_pipe(num, log, cat, **lr_params):
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    log_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scaler', StandardScaler())
    ])

    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipe, num),
        ('log', log_pipe, log),
        ('cat', cat_pipe, cat)
    ])

    return Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=5000, solver='liblinear',
                                          random_state=SEED, **lr_params))
    ])

def save_split(train, te, path):
    s = pd.DataFrame({"PassengerId": train["PassengerId"], "set": "train"})
    s.loc[te, "set"] = "test"
    s.to_csv(path, index=False)

def load_split(train, path):
    s = pd.read_csv(path).set_index("PassengerId").loc[train["PassengerId"], "set"].to_numpy()
    return np.flatnonzero(s == "train"), np.flatnonzero(s == "test")

CATEGORICAL_COLS = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']
CATEGORICAL_COLS_1 = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side']
SPEND_COLS_1 = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalSpend']
NUM_COLS_1 = ['Age', 'CabinNum', 'GroupSize', 'Alone', 'NoSpend']

EXPERIMENTS = {  # nombre: (usar_reglas, numéricas, log1p, categóricas)
    '0_baseline':      (False, ['Age'] + SPEND_COLS,      [],           CATEGORICAL_COLS),
    '1_variables':     (False, NUM_COLS_1 + SPEND_COLS_1, [],           CATEGORICAL_COLS_1),
    '2_log_sustituye': (False, NUM_COLS_1,                SPEND_COLS_1, CATEGORICAL_COLS_1),
    '3_log_y_lineal':  (False, NUM_COLS_1 + SPEND_COLS_1, SPEND_COLS_1, CATEGORICAL_COLS_1),
    '4_edad_tramos':   (False, NUM_COLS_1 + SPEND_COLS_1, [],           CATEGORICAL_COLS_1 + ['AgeGroup']),
    '5_reglas':        (True,  NUM_COLS_1 + SPEND_COLS_1, [],           CATEGORICAL_COLS_1),
    '6_todo':          (True,  NUM_COLS_1 + SPEND_COLS_1, SPEND_COLS_1, CATEGORICAL_COLS_1 + ['AgeGroup']),
}