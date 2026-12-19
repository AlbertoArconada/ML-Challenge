import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crea variables derivadas y aplica imputación determinista por reglas físicas."""
    data = df.copy()

    # 1. Descomponer Cabin (Deck/Num/Side)
    cabin_parts = data["Cabin"].str.split("/", expand=True)
    data["Deck"] = cabin_parts[0]
    data["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
    data["Side"] = cabin_parts[2]

    # 2. Descomponer PassengerId (GGGG_PP)
    data["Group"] = data["PassengerId"].str.split("_").str[0]
    data["GroupSize"] = data.groupby("Group")["PassengerId"].transform("count")
    data["IsAlone"] = (data["GroupSize"] == 1).astype(int)

    # 3. Regla física CryoSleep <-> gastos 0
    cryo_mask = data["CryoSleep"] == True
    data.loc[cryo_mask, SPEND_COLS] = data.loc[cryo_mask, SPEND_COLS].fillna(0.0)

    spend_sum_known = data[SPEND_COLS].sum(axis=1)
    data.loc[data["CryoSleep"].isna() & (spend_sum_known > 0), "CryoSleep"] = False

    # 4. Gasto total, indicador binario de gasto y suavizado logarítmico
    data["TotalSpend"] = data[SPEND_COLS].sum(axis=1, min_count=1)
    data["HasSpend"] = np.where(
        data["TotalSpend"].isna(),
        np.nan,
        (data["TotalSpend"] > 0).astype(float),
    )

    for col in SPEND_COLS + ["TotalSpend"]:
        data[col] = np.log1p(data[col])

    # 5. Eliminar columnas originales de texto libre o ya descompuestas
    cols_to_drop = ["PassengerId", "Cabin", "Name", "Group"]
    data = data.drop(columns=[c for c in cols_to_drop if c in data.columns])

    for col in ["CryoSleep", "VIP"]:
        data[col] = data[col].astype(object)

    return data


def build_preprocessor() -> ColumnTransformer:
    """Construye el ColumnTransformer para ajustar únicamente sobre train en cada fold."""
    num_features = [
        "Age", "CabinNum", "GroupSize", "TotalSpend",
        "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck",
    ]
    cat_features = [
        "HomePlanet", "CryoSleep", "Destination", "VIP",
        "Deck", "Side", "IsAlone", "HasSpend",
    ]

    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_features),
            ("cat", cat_pipeline, cat_features),
        ]
    )
    return preprocessor
