from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo


def save_adult_from_ucimlrepo(
    output_path: str = "data/adult.csv",
    print_info: bool = False,
) -> pd.DataFrame:
    """
    Fetch the UCI Adult dataset (id=2) via `ucimlrepo` and save it as a CSV
    with string `income` labels (`<=50K` / `>50K`) compatible with `pipeline.py`.
    """
    adult = fetch_ucirepo(id=2)

    if print_info:
        print(adult.metadata)
        print(adult.variables)

    X = adult.data.features.copy()
    y = adult.data.targets.copy()

    df = pd.concat([X, y], axis=1)

    # Normalize target column name and clean whitespace / trailing dots (e.g. ">50K." -> ">50K")
    target_col = y.columns[0]
    df["income"] = df[target_col].astype(str).str.strip().str.rstrip(".")
    if target_col != "income":
        df = df.drop(columns=[target_col])

    # Drop completely blank rows if any exist
    df = df.dropna(how="all")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    print(f"Saved {len(df)} rows and {len(df.columns)} columns to '{out_file}'.")
    return df


if __name__ == "__main__":
    save_adult_from_ucimlrepo("data/adult.csv", print_info=False)