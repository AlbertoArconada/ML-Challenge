import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
LUXURY_COLS = ["Spa", "VRDeck", "RoomService"]
BASIC_COLS = ["FoodCourt", "ShoppingMall"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crea variables derivadas e imputa valores ausentes mediante reglas físicas verificadas."""
    data = df.copy()

    # 1. Descomponer Cabin (Deck/Num/Side)
    cabin_parts = data["Cabin"].str.split("/", expand=True)
    data["Deck"] = cabin_parts[0]
    data["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
    data["Side"] = cabin_parts[2]

    # Discretización espacial del número de cabina en bloques de 300
    data["CabinRegion"] = pd.cut(
        data["CabinNum"],
        bins=[-1, 300, 600, 900, 1200, 1500, 2000],
        labels=False,
    ).astype(float)

    # 2. Descomponer PassengerId (GGGG_PP)
    data["Group"] = data["PassengerId"].str.split("_").str[0]
    data["GroupSize"] = data.groupby("Group")["PassengerId"].transform("count")
    data["IsAlone"] = (data["GroupSize"] == 1).astype(int)

    # 3. Imputación determinista de HomePlanet por grupo y cubierta (100% consistente en EDA)
    group_planet = data.groupby("Group")["HomePlanet"].transform("first")
    data["HomePlanet"] = data["HomePlanet"].fillna(group_planet)
    data.loc[data["HomePlanet"].isna() & data["Deck"].isin(["A", "B", "C", "T"]), "HomePlanet"] = "Europa"
    data.loc[data["HomePlanet"].isna() & (data["Deck"] == "G"), "HomePlanet"] = "Earth"

    # 4. Regla física CryoSleep / Edad infantil (<=12) <-> gastos 0
    zero_spend_mask = (data["CryoSleep"] == True) | (data["Age"] <= 12)
    data.loc[zero_spend_mask, SPEND_COLS] = data.loc[zero_spend_mask, SPEND_COLS].fillna(0.0)

    spend_sum_known = data[SPEND_COLS].sum(axis=1)
    data.loc[data["CryoSleep"].isna() & (spend_sum_known > 0), "CryoSleep"] = False

    data["IsChild"] = np.where(data["Age"].isna(), np.nan, (data["Age"] <= 12).astype(float))

    # 5. Variables agregadas de gasto (Total, Lujo vs Básico, Ratio) y suavizado logarítmico
    data["TotalSpend"] = data[SPEND_COLS].sum(axis=1, min_count=1)
    data["LuxurySpend"] = data[LUXURY_COLS].sum(axis=1, min_count=1)
    data["BasicSpend"] = data[BASIC_COLS].sum(axis=1, min_count=1)

    data["LuxuryRatio"] = data["LuxurySpend"] / (data["TotalSpend"] + 1.0)
    data["HasSpend"] = np.where(
        data["TotalSpend"].isna(),
        np.nan,
        (data["TotalSpend"] > 0).astype(float),
    )

    for col in SPEND_COLS + ["TotalSpend", "LuxurySpend", "BasicSpend"]:
        data[col] = np.log1p(data[col])

    # 6. Eliminar columnas originales de texto libre o ya descompuestas
    cols_to_drop = ["PassengerId", "Cabin", "Name", "Group"]
    data = data.drop(columns=[c for c in cols_to_drop if c in data.columns])

    for col in ["CryoSleep", "VIP"]:
        data[col] = data[col].astype(object)

    return data


def build_preprocessor() -> ColumnTransformer:
    """Construye el ColumnTransformer para ajustar únicamente sobre train en cada fold."""
    num_features = [
        "Age", "CabinNum", "GroupSize", "TotalSpend",
        "LuxurySpend", "BasicSpend", "LuxuryRatio",
        "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck",
    ]
    cat_features = [
        "HomePlanet", "CryoSleep", "Destination", "VIP",
        "Deck", "Side", "CabinRegion", "IsAlone", "IsChild", "HasSpend",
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
