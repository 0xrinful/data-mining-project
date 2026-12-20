"""
Universal Data Analysis & Machine Learning Studio
-------------------------------------------------
A general-purpose Streamlit app that works with ANY CSV / Excel dataset.

Sections:
  1. Dashboard          - key numbers about the dataset
  2. Data Explorer      - preview, columns, types, statistics
  3. Data Cleaning      - missing values, duplicates, types, text, outliers
  4. EDA                - univariate, group-by, correlation, bivariate
  5. Visualization      - interactive charts with filtering
  6. Preprocessing      - encoding, scaling, feature engineering, feature selection
  7. Machine Learning   - classification / regression / clustering + ensembles + prediction
  8. Export             - cleaned data, report, results, trained model

Run with:  streamlit run app.py
"""

import io
import re
import zipfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sns.set_theme(style="whitegrid")


# =====================================================================
# Helper functions (general utilities)
# =====================================================================
@st.cache_data(show_spinner=False)
def load_dataset(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Read a CSV or Excel file into a DataFrame."""
    buf = io.BytesIO(file_bytes)
    if file_name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buf)
    return pd.read_csv(buf, low_memory=False)


def split_cols(df: pd.DataFrame):
    """Return (numeric, categorical, datetime) column lists."""
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    dt = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    cat = [c for c in df.columns if c not in num and c not in dt]
    return num, cat, dt


def push_state(new_df: pd.DataFrame, message: str):
    """Save the current data for Undo (max 10 steps), then apply the change."""
    history = st.session_state["history"]
    history.append(st.session_state["df"].copy())
    if len(history) > 10:
        history.pop(0)
    st.session_state["df"] = new_df
    st.session_state["logs"].append(message)


def show_fig(fig, name: str):
    """Display a matplotlib figure with a PNG download button."""
    st.pyplot(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    png = buf.getvalue()
    st.session_state.setdefault("figures", {})[
        re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    ] = png  # used by Export page
    st.download_button(
        "Download chart (PNG)", png, f"{name}.png", "image/png", key=f"dl_{name}"
    )
    plt.close(fig)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


# =====================================================================
# Machine-learning helper functions (no Streamlit code here)
# =====================================================================
def build_preprocessor(num_cols, cat_cols, scale: bool):
    """Impute missing values, optionally scale numbers, one-hot encode text.
    It is fitted on the TRAIN set only, so there is no data leakage."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    parts = []
    if num_cols:
        parts.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        parts.append(("cat", Pipeline(cat_steps), cat_cols))
    return ColumnTransformer(parts)


def get_models(task: str):
    """name -> (estimator, type, small hyper-parameter grid)."""
    if task == "Classification":
        return {
            "Logistic Regression": (
                LogisticRegression(max_iter=1000),
                "Individual",
                {"C": [0.1, 1, 10]},
            ),
            "KNN": (KNeighborsClassifier(), "Individual", {"n_neighbors": [3, 5, 7]}),
            "Naive Bayes": (GaussianNB(), "Individual", {}),
            "SVM": (SVC(), "Individual", {"C": [0.1, 1, 10]}),
            "Decision Tree": (
                DecisionTreeClassifier(random_state=42),
                "Individual",
                {"max_depth": [3, 5, 10, None]},
            ),
            "Random Forest": (
                RandomForestClassifier(random_state=42),
                "Ensemble (Bagging)",
                {"n_estimators": [50, 100, 200]},
            ),
            "Bagging": (
                BaggingClassifier(random_state=42),
                "Ensemble (Bagging)",
                {"n_estimators": [10, 30]},
            ),
            "AdaBoost": (
                AdaBoostClassifier(random_state=42),
                "Ensemble (Boosting)",
                {"n_estimators": [50, 100]},
            ),
            "Gradient Boosting": (
                GradientBoostingClassifier(random_state=42),
                "Ensemble (Boosting)",
                {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]},
            ),
        }
    return {
        "Linear Regression": (LinearRegression(), "Individual", {}),
        "Polynomial Regression (deg 2)": (
            Pipeline([("poly", PolynomialFeatures(2)), ("lr", LinearRegression())]),
            "Individual",
            {},
        ),
        "KNN": (KNeighborsRegressor(), "Individual", {"n_neighbors": [3, 5, 7]}),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=42),
            "Individual",
            {"max_depth": [3, 5, 10, None]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42),
            "Ensemble (Bagging)",
            {"n_estimators": [50, 100, 200]},
        ),
        "Bagging": (
            BaggingRegressor(random_state=42),
            "Ensemble (Bagging)",
            {"n_estimators": [10, 30]},
        ),
        "AdaBoost": (
            AdaBoostRegressor(random_state=42),
            "Ensemble (Boosting)",
            {"n_estimators": [50, 100]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            "Ensemble (Boosting)",
            {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]},
        ),
    }


ENSEMBLE_EXTRA = ["Voting (Ensemble)", "Stacking (Ensemble)"]


def make_voting_or_stacking(name: str, task: str):
    """Combine several models into one ensemble."""
    if task == "Classification":
        base = [
            ("rf", RandomForestClassifier(random_state=42)),
            ("gb", GradientBoostingClassifier(random_state=42)),
            ("lr", LogisticRegression(max_iter=1000)),
        ]
        if name.startswith("Voting"):
            return VotingClassifier(base, voting="soft")
        return StackingClassifier(
            base, final_estimator=LogisticRegression(max_iter=1000), cv=3
        )
    base = [
        ("rf", RandomForestRegressor(random_state=42)),
        ("gb", GradientBoostingRegressor(random_state=42)),
        ("lr", LinearRegression()),
    ]
    if name.startswith("Voting"):
        return VotingRegressor(base)
    return StackingRegressor(base, final_estimator=LinearRegression(), cv=3)


def train_models(
    X, y, task, num_cols, cat_cols, model_names, test_size, scale, use_smote, tune
):
    """Split, preprocess, train and evaluate every selected model."""
    stratify = y if task == "Classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    # Fit preprocessing on the training data only (avoids data leakage)
    prep = build_preprocessor(num_cols, cat_cols, scale)
    Xtr = prep.fit_transform(X_train)
    Xte = prep.transform(X_test)
    feature_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]

    # Optional: balance the classes (training data only)
    Xfit, yfit, smote_msg = Xtr, y_train, None
    if use_smote and task == "Classification":
        try:
            from imblearn.over_sampling import SMOTE

            k = max(1, min(5, int(y_train.value_counts().min()) - 1))
            Xfit, yfit = SMOTE(random_state=42, k_neighbors=k).fit_resample(
                Xtr, y_train
            )
            smote_msg = f"SMOTE applied: {len(y_train)} -> {len(yfit)} training rows."
        except Exception as e:  # missing package, or class too small
            smote_msg = f"SMOTE skipped ({e})."

    catalog = get_models(task)
    results = {}
    for name in model_names:
        if name in ENSEMBLE_EXTRA:
            model, mtype = (
                make_voting_or_stacking(name, task),
                "Ensemble (Voting/Stacking)",
            )
            model.fit(Xfit, yfit)
            params = "-"
        else:
            estimator, mtype, grid = catalog[name]
            if tune and grid:
                gs = GridSearchCV(estimator, grid, cv=3, n_jobs=-1)
                gs.fit(Xfit, yfit)
                model, params = gs.best_estimator_, str(gs.best_params_)
            else:
                model, params = estimator.fit(Xfit, yfit), "default"

        pred = model.predict(Xte)
        row = {
            "Model": name,
            "Type": mtype,
            "Best Params": params,
            "Train Score": round(float(model.score(Xtr, y_train)), 4),
        }
        entry = {"pred": pred, "pipeline": Pipeline([("prep", prep), ("model", model)])}

        if task == "Classification":
            row["Accuracy"] = round(accuracy_score(y_test, pred), 4)
            row["Precision"] = round(
                precision_score(y_test, pred, average="weighted", zero_division=0), 4
            )
            row["Recall"] = round(
                recall_score(y_test, pred, average="weighted", zero_division=0), 4
            )
            row["F1"] = round(
                f1_score(y_test, pred, average="weighted", zero_division=0), 4
            )
            row["AUC"] = np.nan
            classes = list(model.classes_)
            if len(classes) == 2:
                if hasattr(model, "predict_proba"):
                    score = model.predict_proba(Xte)[:, 1]
                elif hasattr(model, "decision_function"):
                    score = model.decision_function(Xte)
                else:
                    score = None
                if score is not None:
                    entry["score"] = score
                    row["AUC"] = round(roc_auc_score(y_test == classes[1], score), 4)
        else:
            mse = mean_squared_error(y_test, pred)
            row["MAE"] = round(mean_absolute_error(y_test, pred), 4)
            row["MSE"] = round(mse, 4)
            row["RMSE"] = round(float(np.sqrt(mse)), 4)
            row["R2"] = round(r2_score(y_test, pred), 4)

        if hasattr(model, "feature_importances_"):
            entry["importance"] = pd.Series(
                model.feature_importances_, index=feature_names
            ).sort_values(ascending=False)
        entry["row"] = row
        results[name] = entry

    table = pd.DataFrame([r["row"] for r in results.values()])
    main_metric = "F1" if task == "Classification" else "R2"
    table = table.sort_values(main_metric, ascending=False).reset_index(drop=True)

    return {
        "task": task,
        "results": results,
        "table": table,
        "main_metric": main_metric,
        "y_test": y_test,
        "classes": sorted(y.unique().tolist(), key=str)
        if task == "Classification"
        else None,
        "features": list(X.columns),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "defaults": {
            c: float(X[c].median()) if X[c].notna().any() else 0.0 for c in num_cols
        },
        "choices": {c: X[c].dropna().unique().tolist() for c in cat_cols},
        "smote_msg": smote_msg,
        "target": y.name,
    }


# =====================================================================
# Page 1: Dashboard
# =====================================================================
def page_dashboard(df):
    st.header("Dashboard")
    num, cat, dt = split_cols(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    c5.metric("Numeric / Text cols", f"{len(num)} / {len(cat)}")

    left, right = st.columns(2)
    with left:
        st.subheader("Column types")
        counts = df.dtypes.astype(str).value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.barplot(
            x=counts.index,
            y=counts.values,
            hue=counts.index,
            palette="viridis",
            legend=False,
            ax=ax,
        )
        ax.set_ylabel("Number of columns")
        show_fig(fig, "dashboard_dtypes")
    with right:
        st.subheader("Missing values (%)")
        miss = (df.isna().mean() * 100).sort_values(ascending=False)
        miss = miss[miss > 0].head(10)
        if miss.empty:
            st.success("No missing values.")
        else:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.barplot(
                x=miss.values,
                y=miss.index,
                hue=miss.index,
                palette="rocket",
                legend=False,
                ax=ax,
            )
            ax.set_xlabel("Missing (%)")
            show_fig(fig, "dashboard_missing")


# =====================================================================
# Page 2: Data Explorer
# =====================================================================
def page_explorer(df):
    st.header("Data Explorer")
    num, cat, dt = split_cols(df)
    st.info(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    a, b = st.columns(2)
    n = a.slider("Rows to show", 5, min(50, max(5, len(df))), min(10, max(5, len(df))))
    st.subheader("First records")
    st.dataframe(df.head(n))
    st.subheader("Last records")
    st.dataframe(df.tail(n))

    st.subheader("Columns, data types & quality")
    schema = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null": df.notna().sum().values,
            "Missing": df.isna().sum().values,
            "Missing (%)": (df.isna().mean() * 100).round(2).values,
            "Unique Values": df.nunique().values,
        }
    )
    st.dataframe(schema)

    c1, c2 = st.columns(2)
    c1.write(f"**Numerical columns ({len(num)}):** {', '.join(num) if num else 'none'}")
    c2.write(
        f"**Categorical / text columns ({len(cat)}):** {', '.join(cat) if cat else 'none'}"
    )

    st.subheader("Descriptive statistics")
    if num:
        st.markdown("**Numerical**")
        st.dataframe(df[num].describe().T)
    if cat:
        st.markdown("**Categorical**")
        st.dataframe(df[cat].describe().T)


# =====================================================================
# Page 3: Data Cleaning
# =====================================================================
def page_cleaning(df):
    st.header("Data Cleaning")
    t1, t2, t3, t4, t5 = st.tabs(
        [
            "Missing Values",
            "Duplicates",
            "Data Types",
            "Text & Inconsistencies",
            "Outliers",
        ]
    )
    num, cat, dt = split_cols(df)

    # ---------- Missing values ----------
    with t1:
        miss = df.isna().sum()
        miss = miss[miss > 0].sort_values(ascending=False)
        if miss.empty:
            st.success("No missing values in the dataset.")
        else:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Column": miss.index,
                        "Missing": miss.values,
                        "Missing (%)": (miss.values / len(df) * 100).round(2),
                    }
                )
            )

            st.markdown("**Option A – Drop**")
            st.caption(
                "Dropping is fine when only a few values are missing. Drop a whole column when most of it is empty."
            )
            d1, d2 = st.columns(2)
            with d1:
                subset = st.multiselect(
                    "Drop rows with missing values in (empty = any column)",
                    miss.index.tolist(),
                )
                if st.button("Drop rows"):
                    new = df.dropna(subset=subset or None).reset_index(drop=True)
                    if len(new) == 0:
                        st.error("This would remove all rows. Impute instead.")
                    else:
                        push_state(
                            new,
                            f"Dropped {len(df) - len(new):,} rows with missing values.",
                        )
                        st.rerun()
            with d2:
                thr = st.slider("Drop columns with missing % above", 5, 95, 50)
                too_many = [c for c in miss.index if miss[c] / len(df) * 100 > thr]
                st.caption(f"Columns above threshold: {too_many or 'none'}")
                if st.button("Drop these columns", disabled=not too_many):
                    push_state(
                        df.drop(columns=too_many),
                        f"Dropped columns with >{thr}% missing: {', '.join(too_many)}.",
                    )
                    st.rerun()

            st.markdown("**Option B – Fill (impute)**")
            st.caption(
                "Median is robust to outliers, mean suits symmetric data, mode is used for text columns."
            )
            if st.button("Auto-fill everything (median for numbers, mode for text)"):
                new = df.copy()
                for c in miss.index:
                    if pd.api.types.is_numeric_dtype(new[c]):
                        new[c] = new[c].fillna(new[c].median())
                    else:
                        modes = new[c].mode(dropna=True)
                        new[c] = new[c].fillna(
                            modes.iloc[0] if len(modes) else "Missing"
                        )
                push_state(new, f"Auto-filled {len(miss)} columns.")
                st.rerun()

            f1, f2, f3 = st.columns(3)
            col = f1.selectbox("Column", miss.index.tolist())
            is_num = pd.api.types.is_numeric_dtype(df[col])
            strategy = f2.selectbox(
                "Strategy", ["Mean", "Median", "Mode", "Constant value", "Forward fill"]
            )
            const = (
                f3.text_input("Constant", "0" if is_num else "Missing")
                if strategy == "Constant value"
                else None
            )
            if st.button("Fill this column"):
                new = df.copy()
                try:
                    if strategy in ("Mean", "Median") and not is_num:
                        raise ValueError("Mean/Median need a numeric column.")
                    if strategy == "Mean":
                        new[col] = new[col].fillna(new[col].mean())
                    elif strategy == "Median":
                        new[col] = new[col].fillna(new[col].median())
                    elif strategy == "Mode":
                        new[col] = new[col].fillna(new[col].mode(dropna=True).iloc[0])
                    elif strategy == "Constant value":
                        new[col] = new[col].fillna(float(const) if is_num else const)
                    else:
                        new[col] = new[col].ffill()
                    push_state(new, f"Filled '{col}' using {strategy}.")
                    st.rerun()
                except (ValueError, IndexError) as e:
                    st.error(str(e))

    # ---------- Duplicates ----------
    with t2:
        subset = st.multiselect(
            "Check duplicates on these columns (empty = all columns)",
            df.columns.tolist(),
        )
        dups = int(df.duplicated(subset=subset or None).sum())
        st.write(f"Found **{dups:,}** duplicate rows.")
        if dups:
            st.dataframe(df[df.duplicated(subset=subset or None, keep=False)].head(30))
            st.caption(
                "Duplicates repeat the same information and can bias statistics and models, so we keep only one copy."
            )
            if st.button("Remove duplicates (keep first)"):
                new = df.drop_duplicates(subset=subset or None).reset_index(drop=True)
                push_state(new, f"Removed {dups:,} duplicate rows.")
                st.rerun()
        else:
            st.success("No duplicates found.")

    # ---------- Data types ----------
    with t3:
        col = st.selectbox("Column", df.columns.tolist(), key="type_col")
        st.write(f"Current type: `{df[col].dtype}`")
        new_type = st.selectbox(
            "Convert to",
            ["Numeric (float)", "Integer", "Text", "Date/Time", "Category"],
        )
        if st.button("Convert"):
            new = df.copy()
            if new_type == "Numeric (float)":
                new[col] = pd.to_numeric(new[col], errors="coerce")
            elif new_type == "Integer":
                new[col] = (
                    pd.to_numeric(new[col], errors="coerce").round().astype("Int64")
                )
            elif new_type == "Text":
                new[col] = new[col].astype("string")
            elif new_type == "Date/Time":
                new[col] = pd.to_datetime(new[col], errors="coerce")
            else:
                new[col] = new[col].astype("category")
            lost = int(new[col].isna().sum() - df[col].isna().sum())
            push_state(
                new,
                f"Converted '{col}' to {new_type} ({max(lost, 0)} values became missing).",
            )
            st.rerun()

        st.markdown("**Drop / rename columns**")
        r1, r2 = st.columns(2)
        with r1:
            drop = st.multiselect("Columns to drop (e.g. IDs)", df.columns.tolist())
            if st.button("Drop selected", disabled=not drop):
                push_state(
                    df.drop(columns=drop), f"Dropped columns: {', '.join(drop)}."
                )
                st.rerun()
        with r2:
            old = st.selectbox("Column to rename", df.columns.tolist(), key="ren_old")
            new_name = st.text_input("New name", old)
            if st.button("Rename", disabled=not new_name.strip() or new_name == old):
                push_state(
                    df.rename(columns={old: new_name.strip()}),
                    f"Renamed '{old}' to '{new_name.strip()}'.",
                )
                st.rerun()

    # ---------- Text inconsistencies ----------
    with t4:
        if not cat:
            st.info("No text columns.")
        else:
            st.caption(
                "Values like 'Male', 'male ' and 'MALE' are the same category written differently."
            )
            cols = st.multiselect("Text columns", cat)
            style = st.selectbox(
                "Format", ["Trim spaces only", "lowercase", "UPPERCASE", "Title Case"]
            )
            if st.button("Apply formatting", disabled=not cols):
                new = df.copy()
                for c in cols:
                    s = (
                        new[c]
                        .astype("string")
                        .str.strip()
                        .str.replace(r"\s+", " ", regex=True)
                    )
                    if style == "lowercase":
                        s = s.str.lower()
                    elif style == "UPPERCASE":
                        s = s.str.upper()
                    elif style == "Title Case":
                        s = s.str.title()
                    new[c] = s
                push_state(new, f"Formatted {len(cols)} text column(s): {style}.")
                st.rerun()

        st.markdown("**Find & replace a value**")
        c1, c2, c3 = st.columns(3)
        rcol = c1.selectbox("Column", df.columns.tolist(), key="rep_col")
        find = c2.text_input("Find")
        repl = c3.text_input("Replace with (leave empty for missing)")
        if st.button("Replace", disabled=find == ""):
            new = df.copy()
            numeric = pd.api.types.is_numeric_dtype(new[rcol])
            try:
                f = float(find) if numeric else find
                r = (float(repl) if numeric else repl) if repl != "" else np.nan
                n = int((new[rcol] == f).sum())
                if n == 0:
                    st.warning("No matching values.")
                else:
                    new[rcol] = new[rcol].replace(f, r)
                    push_state(new, f"Replaced {n} value(s) '{find}' in '{rcol}'.")
                    st.rerun()
            except ValueError:
                st.error("This column is numeric – enter numbers only.")

    # ---------- Outliers ----------
    with t5:
        if not num:
            st.info("No numeric columns.")
        else:
            col = st.selectbox("Numeric column", num, key="out_col")
            method = st.radio("Method", ["IQR", "Z-score"], horizontal=True)
            s = df[col].dropna()
            if method == "IQR":
                k = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1)
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            else:
                z = st.slider("Z-score threshold", 2.0, 4.0, 3.0, 0.1)
                low, high = s.mean() - z * s.std(), s.mean() + z * s.std()
            mask = (df[col] < low) | (df[col] > high)
            n_out = int(mask.sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Lower bound", f"{low:.2f}")
            m2.metric("Upper bound", f"{high:.2f}")
            m3.metric("Outliers", f"{n_out:,}")

            fig, ax = plt.subplots(figsize=(9, 2.3))
            sns.boxplot(x=s, color="steelblue", ax=ax)
            ax.set_title(f"Boxplot of {col}")
            show_fig(fig, f"outliers_{col}")

            if n_out:
                st.caption(
                    "Capping keeps all rows (good for small data). Dropping removes the rows (good for clear errors)."
                )
                o1, o2 = st.columns(2)
                if o1.button("Cap outliers to the bounds"):
                    new = df.copy()
                    new[col] = new[col].clip(low, high)
                    push_state(new, f"Capped {n_out} outliers in '{col}' ({method}).")
                    st.rerun()
                if o2.button("Drop outlier rows"):
                    push_state(
                        df[~mask].reset_index(drop=True),
                        f"Dropped {n_out} outlier rows from '{col}' ({method}).",
                    )
                    st.rerun()
            else:
                st.success("No outliers detected.")


# =====================================================================
# Page 4: Exploratory Data Analysis
# =====================================================================
def page_eda(df):
    st.header("Exploratory Data Analysis")
    num, cat, dt = split_cols(df)
    group_cols = [c for c in df.columns if df[c].nunique() <= 50]
    t1, t2, t3, t4 = st.tabs(
        ["Univariate", "Group-By & Aggregation", "Correlation", "Bivariate"]
    )

    with t1:
        col = st.selectbox("Choose a column", df.columns.tolist(), key="uni_col")
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            mode = s.mode(dropna=True)
            stats = pd.DataFrame(
                {
                    "Statistic": [
                        "Mean",
                        "Median",
                        "Mode",
                        "Std",
                        "Min",
                        "Max",
                        "Skewness",
                    ],
                    "Value": [
                        s.mean(),
                        s.median(),
                        mode.iloc[0] if len(mode) else np.nan,
                        s.std(),
                        s.min(),
                        s.max(),
                        s.skew(),
                    ],
                }
            )
            c1, c2 = st.columns([1, 2])
            c1.dataframe(stats)
            with c2:
                fig, ax = plt.subplots(figsize=(7, 3.5))
                sns.histplot(s.dropna(), kde=s.nunique() > 1, color="steelblue", ax=ax)
                ax.set_title(f"Distribution of {col}")
                show_fig(fig, f"uni_{col}")
            if abs(s.skew()) > 1:
                st.info(
                    f"Insight: '{col}' is strongly skewed ({s.skew():.2f}); the median describes it better than the mean."
                )
        else:
            vc = s.value_counts(dropna=False).reset_index()
            vc.columns = [col, "Count"]
            vc["Percent (%)"] = (vc["Count"] / len(s) * 100).round(2)
            st.dataframe(vc.head(30))
            if len(vc):
                st.info(
                    f"Insight: the most frequent value is '{vc.iloc[0, 0]}' ({vc.iloc[0, 2]}% of rows)."
                )

    with t2:
        if not group_cols or not num:
            st.info("Need at least one grouping column and one numeric column.")
        else:
            c1, c2, c3 = st.columns(3)
            g = c1.selectbox("Group by", group_cols)
            v = c2.selectbox("Value column", [c for c in num if c != g] or num)
            aggs = c3.multiselect(
                "Aggregations",
                ["mean", "median", "sum", "count", "min", "max", "std"],
                default=["mean", "count"],
            )
            if aggs:
                table = df.groupby(g, dropna=False)[v].agg(aggs).round(3).reset_index()
                st.dataframe(table)
                st.download_button(
                    "Download table (CSV)",
                    to_csv_bytes(table),
                    f"groupby_{g}_{v}.csv",
                    "text/csv",
                )

    with t3:
        if len(num) < 2:
            st.info("Need at least 2 numeric columns.")
        else:
            c1, c2 = st.columns([3, 1])
            cols = c1.multiselect("Columns", num, default=num[:12])
            method = c2.selectbox("Method", ["pearson", "spearman", "kendall"])
            if len(cols) >= 2:
                corr = df[cols].corr(method=method)
                size = max(6, min(13, len(cols) * 0.8))
                fig, ax = plt.subplots(figsize=(size, size * 0.75))
                sns.heatmap(
                    corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax
                )
                ax.set_title(f"{method.title()} correlation")
                show_fig(fig, "eda_corr")
                pairs = (
                    corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                    .stack()
                    .reset_index()
                )
                pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
                pairs = pairs.reindex(
                    pairs["Correlation"].abs().sort_values(ascending=False).index
                ).head(10)
                st.markdown("**Strongest relationships**")
                st.dataframe(pairs.round(3))

    with t4:
        a, b = st.columns(2)
        x = a.selectbox("Variable 1", df.columns.tolist(), key="bi_x")
        y = b.selectbox("Variable 2", [c for c in df.columns if c != x], key="bi_y")
        xn, yn = (
            pd.api.types.is_numeric_dtype(df[x]),
            pd.api.types.is_numeric_dtype(df[y]),
        )
        if xn and yn:
            r = df[[x, y]].corr().iloc[0, 1]
            st.metric("Pearson correlation", f"{r:.3f}")
            sample = df[[x, y]].dropna().sample(min(3000, len(df)), random_state=42)
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.regplot(
                data=sample,
                x=x,
                y=y,
                scatter_kws={"alpha": 0.3},
                line_kws={"color": "crimson"},
                ax=ax,
            )
            show_fig(fig, f"bi_{x}_{y}")
        elif xn != yn:
            catc, numc = (y, x) if xn else (x, y)
            if df[catc].nunique() > 50:
                st.warning(f"'{catc}' has too many unique values to group.")
            else:
                st.dataframe(df.groupby(catc)[numc].describe().round(2))
        else:
            if df[x].nunique() > 50 or df[y].nunique() > 50:
                st.warning("Too many unique values for a cross-tab.")
            else:
                st.dataframe(pd.crosstab(df[x], df[y]))


# =====================================================================
# Page 5: Visualization
# =====================================================================
def page_viz(df_current):
    st.header("Visualization")
    source = st.radio(
        "Data to plot", ["Current (cleaned) data", "Original data"], horizontal=True
    )
    df = st.session_state["raw_df"] if source.startswith("Original") else df_current

    # ---- Interactive filter ----
    with st.expander("Optional filter"):
        fcol = st.selectbox("Filter column", ["None"] + df.columns.tolist())
        if fcol != "None":
            if pd.api.types.is_numeric_dtype(df[fcol]) and df[fcol].nunique() > 1:
                lo, hi = float(df[fcol].min()), float(df[fcol].max())
                rng = st.slider("Range", lo, hi, (lo, hi))
                df = df[df[fcol].between(*rng)]
            else:
                vals = df[fcol].dropna().unique().tolist()
                chosen = st.multiselect("Keep values", vals, default=vals[:20])
                df = df[df[fcol].isin(chosen)]
            st.caption(f"{len(df):,} rows after filtering.")

    num, cat, dt = split_cols(df)
    low_card = [c for c in df.columns if 1 <= df[c].nunique() <= 50]
    chart = st.selectbox(
        "Chart type",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Count Plot",
            "Correlation Heatmap",
        ],
    )
    if df.empty:
        st.warning("No data to plot.")
        return

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ok = True

    if chart == "Histogram":
        if not num:
            ok = False
        else:
            c1, c2, c3 = st.columns(3)
            x = c1.selectbox("Numeric column", num)
            hue = c2.selectbox(
                "Split by (optional)",
                ["None"] + [c for c in low_card if c != x and df[c].nunique() <= 10],
            )
            bins = c3.slider("Bins", 5, 80, 30)
            sns.histplot(
                data=df,
                x=x,
                hue=None if hue == "None" else hue,
                bins=bins,
                kde=df[x].nunique() > 1,
                ax=ax,
            )
            ax.set_title(f"Distribution of {x}")

    elif chart == "Bar Chart":
        if not low_card or not num:
            ok = False
        else:
            c1, c2, c3, c4 = st.columns(4)
            x = c1.selectbox("Category", low_card)
            y = c2.selectbox("Numeric value", [c for c in num if c != x] or num)
            agg = c3.selectbox("Aggregation", ["mean", "median", "sum", "count"])
            top = c4.slider("Max categories", 3, 25, 10)
            data = df.groupby(x)[y].agg(agg).sort_values(ascending=False).head(top)
            sns.barplot(
                x=data.index.astype(str),
                y=data.values,
                hue=data.index.astype(str),
                palette="viridis",
                legend=False,
                ax=ax,
            )
            ax.set_xlabel(x)
            ax.set_ylabel(f"{agg} of {y}")
            ax.set_title(f"{agg.title()} of {y} by {x}")
            plt.xticks(rotation=30, ha="right")

    elif chart == "Pie Chart":
        if not low_card:
            ok = False
        else:
            c1, c2 = st.columns(2)
            x = c1.selectbox("Category", low_card)
            top = c2.slider("Max slices", 2, 12, 6)
            vc = df[x].value_counts().head(top)
            ax.pie(
                vc.values,
                labels=vc.index.astype(str),
                autopct="%1.1f%%",
                startangle=90,
                colors=sns.color_palette("viridis", len(vc)),
            )
            ax.set_title(f"Share of each {x}")

    elif chart == "Box Plot":
        if not num:
            ok = False
        else:
            c1, c2 = st.columns(2)
            y = c1.selectbox("Numeric column", num)
            x = c2.selectbox(
                "Group by (optional)",
                ["None"] + [c for c in low_card if c != y and df[c].nunique() <= 15],
            )
            if x == "None":
                sns.boxplot(y=df[y], color="steelblue", ax=ax)
            else:
                sns.boxplot(
                    data=df, x=x, y=y, hue=x, palette="viridis", legend=False, ax=ax
                )
                plt.xticks(rotation=30, ha="right")
            ax.set_title(f"Box plot of {y}")

    elif chart == "Scatter Plot":
        if len(num) < 2:
            ok = False
        else:
            c1, c2, c3 = st.columns(3)
            x = c1.selectbox("X (numeric)", num)
            y = c2.selectbox("Y (numeric)", [c for c in num if c != x])
            hue = c3.selectbox(
                "Color by (optional)",
                ["None"]
                + [c for c in low_card if c not in (x, y) and df[c].nunique() <= 12],
            )
            data = df[[x, y] + ([] if hue == "None" else [hue])].dropna()
            data = data.sample(min(3000, len(data)), random_state=42)
            sns.scatterplot(
                data=data,
                x=x,
                y=y,
                hue=None if hue == "None" else hue,
                alpha=0.6,
                ax=ax,
            )
            ax.set_title(f"{y} vs {x}")

    elif chart == "Line Chart":
        if not num:
            ok = False
        else:
            c1, c2 = st.columns(2)
            x = c1.selectbox("X axis (ordered column)", df.columns.tolist())
            y = c2.selectbox("Y (numeric)", [c for c in num if c != x] or num)
            data = df[[x, y]].dropna().groupby(x)[y].mean().reset_index().sort_values(x)
            if len(data) > 500:
                data = data.iloc[:: len(data) // 500 + 1]
            ax.plot(
                data[x].astype(str) if data[x].dtype == object else data[x],
                data[y],
                marker="o",
                markersize=3,
            )
            ax.set_xlabel(x)
            ax.set_ylabel(f"mean {y}")
            ax.set_title(f"{y} over {x}")
            plt.xticks(rotation=30, ha="right")

    elif chart == "Count Plot":
        if not low_card:
            ok = False
        else:
            c1, c2 = st.columns(2)
            x = c1.selectbox("Category", low_card)
            hue = c2.selectbox(
                "Split by (optional)",
                ["None"] + [c for c in low_card if c != x and df[c].nunique() <= 10],
            )
            order = df[x].value_counts().index[:15]
            sns.countplot(
                data=df[df[x].isin(order)],
                x=x,
                order=order,
                hue=x if hue == "None" else hue,
                palette="viridis",
                legend=hue != "None",
                ax=ax,
            )
            ax.set_title(f"Count of {x}")
            plt.xticks(rotation=30, ha="right")

    else:  # Correlation heatmap
        if len(num) < 2:
            ok = False
        else:
            cols = st.multiselect("Columns", num, default=num[:12])
            if len(cols) >= 2:
                sns.heatmap(
                    df[cols].corr(),
                    annot=True,
                    fmt=".2f",
                    cmap="coolwarm",
                    center=0,
                    ax=ax,
                )
                ax.set_title("Correlation heatmap")
            else:
                ok = False

    if ok:
        plt.tight_layout()
        show_fig(fig, f"viz_{chart.replace(' ', '_')}")
    else:
        plt.close(fig)
        st.info(
            "This chart needs suitable columns (check the data types) – try another chart or clean the data first."
        )


# =====================================================================
# Page 6: Preprocessing
# =====================================================================
def page_preprocessing(df):
    st.header("Data Preprocessing")
    st.caption(
        "Tip: the Machine Learning page already imputes, scales and encodes INSIDE its own pipeline (after the train/test split), "
        "so there is no data leakage. Use this page to prepare/export data or to see the effect of each technique."
    )
    num, cat, dt = split_cols(df)
    t1, t2, t3, t4 = st.tabs(
        ["Encoding", "Scaling", "Feature Engineering", "Feature Selection"]
    )

    with t1:
        if not cat:
            st.info("No categorical columns left.")
        else:
            method = st.radio(
                "Method",
                ["Label Encoding", "Custom Mapping (manual)", "One-Hot Encoding"],
                horizontal=True,
            )

            if method == "Label Encoding":
                st.caption(
                    "Gives each category a number automatically (alphabetical order: 0, 1, 2 ...). "
                    "The mapping is shown below and saved in the history."
                )
                cols = st.multiselect("Columns", cat, key="lab_cols")
                for c in cols:  # show the mapping that will be used
                    cats = df[c].astype("category").cat.categories
                    with st.expander(f"Mapping for '{c}' ({len(cats)} categories)"):
                        st.dataframe(
                            pd.DataFrame(
                                {"Category": cats.astype(str), "Code": range(len(cats))}
                            )
                        )
                if st.button("Apply label encoding", disabled=not cols):
                    new = df.copy()
                    maps = []
                    for c in cols:
                        cats = new[c].astype("category").cat.categories
                        new[c] = new[c].astype("category").cat.codes.replace(-1, np.nan)
                        maps.append(
                            f"{c}: "
                            + ", ".join(f"{k}={i}" for i, k in enumerate(cats[:10]))
                            + (" ..." if len(cats) > 10 else "")
                        )
                    push_state(new, "Label encoding -> " + " | ".join(maps) + ".")
                    st.rerun()

            elif method == "Custom Mapping (manual)":
                st.caption(
                    "You choose the number of every category yourself (e.g. Low=0, Medium=1, High=2 or No=0, Yes=1). "
                    "Give two categories the same number to merge them. Missing values stay missing."
                )
                eligible = [c for c in cat if 1 <= df[c].nunique() <= 30]
                if not eligible:
                    st.info("No text column with 30 or fewer categories.")
                else:
                    col = st.selectbox("Column", eligible, key="map_col")
                    values = sorted(df[col].dropna().unique().tolist(), key=str)
                    mapping = {}
                    grid = st.columns(min(4, max(1, len(values))))
                    for i, v in enumerate(values):
                        with grid[i % len(grid)]:
                            mapping[v] = st.number_input(
                                str(v), value=i, step=1, key=f"map_{col}_{i}"
                            )
                    if st.button("Apply custom mapping"):
                        new = df.copy()
                        new[col] = new[col].map(mapping)
                        push_state(
                            new,
                            f"Custom mapping on '{col}': "
                            + ", ".join(f"{k}={v}" for k, v in mapping.items())
                            + ".",
                        )
                        st.rerun()

            else:
                st.caption(
                    "Creates one 0/1 column per category. Best for unordered categories (no fake order)."
                )
                cols = st.multiselect("Columns", cat, key="ohe_cols")
                drop_first = st.checkbox(
                    "Drop first category (avoids redundant column)", value=True
                )
                if st.button("Apply one-hot encoding", disabled=not cols):
                    new = df.copy()
                    for c in cols:
                        new[c] = new[c].astype(object).fillna("Missing")
                    new = pd.get_dummies(
                        new, columns=cols, drop_first=drop_first, dtype=int
                    )
                    push_state(new, f"One-hot encoding on: {', '.join(cols)}.")
                    st.rerun()

    with t2:
        if not num:
            st.info("No numeric columns.")
        else:
            method = st.radio(
                "Scaler", ["StandardScaler", "MinMaxScaler"], horizontal=True
            )
            st.caption(
                "StandardScaler: mean 0, std 1 (good for KNN, SVM, Logistic Regression). MinMaxScaler: range 0–1."
            )
            cols = st.multiselect("Numeric columns to scale", num)
            if st.button("Apply scaling", disabled=not cols):
                new = df.copy()
                scaler = (
                    StandardScaler() if method == "StandardScaler" else MinMaxScaler()
                )
                new[cols] = scaler.fit_transform(new[cols])
                push_state(new, f"{method} on: {', '.join(cols)}.")
                st.rerun()

    with t3:
        if not num:
            st.info("No numeric columns.")
        else:
            op = st.selectbox(
                "New feature",
                [
                    "A + B",
                    "A - B",
                    "A * B",
                    "A / B",
                    "log(1 + A)",
                    "A squared",
                    "Bin A into groups",
                ],
            )
            a = st.selectbox("Column A", num)
            b = (
                st.selectbox("Column B", [c for c in num if c != a] or num)
                if op in ("A + B", "A - B", "A * B", "A / B")
                else None
            )
            bins = (
                st.slider("Number of groups", 2, 10, 4)
                if op.startswith("Bin")
                else None
            )
            name = st.text_input("New column name", f"{a}_new")
            if st.button(
                "Create feature", disabled=not name.strip() or name in df.columns
            ):
                new = df.copy()
                if op == "A + B":
                    new[name] = new[a] + new[b]
                elif op == "A - B":
                    new[name] = new[a] - new[b]
                elif op == "A * B":
                    new[name] = new[a] * new[b]
                elif op == "A / B":
                    new[name] = new[a] / new[b].replace(0, np.nan)
                elif op == "log(1 + A)":
                    new[name] = np.log1p(new[a].clip(lower=0))
                elif op == "A squared":
                    new[name] = new[a] ** 2
                else:
                    new[name] = pd.cut(new[a], bins=bins).astype(str)
                push_state(new, f"Created feature '{name}' ({op}).")
                st.rerun()

    with t4:
        st.markdown("**Remove constant columns** (they carry no information)")
        const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
        st.write(f"Constant columns: {const_cols or 'none'}")
        if st.button("Drop constant columns", disabled=not const_cols):
            push_state(
                df.drop(columns=const_cols),
                f"Dropped constant columns: {', '.join(const_cols)}.",
            )
            st.rerun()

        st.markdown("**Keep the most important features** (Random Forest importance)")
        target = st.selectbox("Target column", df.columns.tolist(), key="fs_target")
        X, y = df.drop(columns=[target]), df[target]
        if X.shape[1] < 2:
            st.info("Need at least 2 feature columns.")
        elif (
            X.select_dtypes(exclude=[np.number]).shape[1]
            or X.isna().any().any()
            or y.isna().any()
        ):
            st.warning(
                "Feature selection here needs numeric features without missing values. Encode and fill first."
            )
        else:
            is_class = (not pd.api.types.is_numeric_dtype(y)) or y.nunique() <= 15
            model = (RandomForestClassifier if is_class else RandomForestRegressor)(
                n_estimators=100, random_state=42, n_jobs=-1
            )
            model.fit(X, y)
            imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(
                ascending=False
            )
            k = st.slider(
                "Number of features to keep", 1, X.shape[1], min(10, X.shape[1])
            )
            fig, ax = plt.subplots(figsize=(8, max(3, min(len(imp), 20) * 0.3)))
            imp.head(20).iloc[::-1].plot(kind="barh", ax=ax, color="steelblue")
            ax.set_xlabel("Importance")
            show_fig(fig, "feature_importance_select")
            if st.button(f"Keep top {k} features"):
                keep = imp.head(k).index.tolist() + [target]
                push_state(df[keep], f"Kept top {k} features by importance.")
                st.rerun()


# =====================================================================
# Page 7: Machine Learning
# =====================================================================
def page_ml(df):
    st.header("Machine Learning")
    task = st.radio(
        "Problem type", ["Classification", "Regression", "Clustering"], horizontal=True
    )
    usable = [c for c in df.columns if not pd.api.types.is_datetime64_any_dtype(df[c])]

    if task == "Clustering":
        clustering_ui(df)
        return

    model_load_ui()

    # ---- Setup ----
    target = st.selectbox(
        "Target column (what we want to predict)", usable, index=len(usable) - 1
    )
    if task == "Regression" and not pd.api.types.is_numeric_dtype(df[target]):
        st.error(
            "Regression needs a numeric target. Choose another column or use Classification."
        )
        return
    if task == "Classification" and df[target].nunique() > 20:
        st.warning(
            f"'{target}' has {df[target].nunique()} unique values – it may be a numeric target (use Regression) or an ID."
        )

    feats = st.multiselect(
        "Feature columns",
        [c for c in usable if c != target],
        default=[c for c in usable if c != target],
        key=f"feats_{target}",
    )
    if not feats:
        st.info("Select at least one feature.")
        return

    c1, c2, c3, c4 = st.columns(4)
    test_size = c1.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    scale = c2.checkbox("Scale numeric features", value=True)
    smote = c3.checkbox(
        "Balance classes (SMOTE)", value=False, disabled=task != "Classification"
    )
    tune = c4.checkbox("Tune hyper-parameters", value=False)

    all_names = list(get_models(task).keys()) + ENSEMBLE_EXTRA
    chosen = st.multiselect(
        "Models",
        all_names,
        default=[n for n in all_names if "SVM" not in n and "Stacking" not in n],
    )

    if st.button("Train & Evaluate", type="primary"):
        data = df[feats + [target]].dropna(subset=[target])
        X, y = data[feats], data[target]
        num_cols = [c for c in feats if pd.api.types.is_numeric_dtype(X[c])]
        cat_cols = [c for c in feats if c not in num_cols]
        if not chosen:
            st.warning("Select at least one model.")
        elif task == "Classification" and y.nunique() < 2:
            st.error("The target needs at least 2 classes.")
        else:
            with st.spinner("Training models..."):
                try:
                    st.session_state["ml"] = train_models(
                        X,
                        y,
                        task,
                        num_cols,
                        cat_cols,
                        chosen,
                        test_size,
                        scale,
                        smote,
                        tune,
                    )
                    st.session_state["logs"].append(
                        f"Trained {len(chosen)} {task.lower()} models on target '{target}'."
                    )
                except Exception as e:
                    st.error(f"Training failed: {e}")

    ml = st.session_state.get("ml")
    if not ml or ml["task"] != task:
        return
    show_ml_results(ml)
    st.divider()
    model_save_ui(ml)
    st.divider()
    st.subheader("Make predictions")
    pick = st.selectbox("Model to use", ml["table"]["Model"].tolist(), key="pred_model")
    prediction_ui(make_bundle(ml, pick), prefix="pred")


def show_ml_results(ml):
    task, table, metric = ml["task"], ml["table"], ml["main_metric"]
    st.subheader("Model comparison")
    if ml["smote_msg"]:
        st.caption(ml["smote_msg"])
    st.dataframe(table)

    # Bar chart comparing the main metric
    fig, ax = plt.subplots(figsize=(9, max(3, len(table) * 0.45)))
    sns.barplot(data=table, y="Model", x=metric, hue="Type", dodge=False, ax=ax)
    ax.set_title(f"Models ranked by {metric}")
    show_fig(fig, "ml_comparison")

    # Interpretation: did ensembles help?
    best = table.iloc[0]
    st.success(f"Best model: **{best['Model']}** ({metric} = {best[metric]}).")
    indiv = table[table["Type"] == "Individual"]
    ens = table[table["Type"] != "Individual"]
    if len(indiv) and len(ens):
        bi, be = indiv[metric].max(), ens[metric].max()
        diff = be - bi
        if diff > 0:
            st.write(
                f"Ensemble learning **improved** the result: best ensemble {metric} = {be} vs best single model = {bi} (+{diff:.4f})."
            )
        else:
            st.write(
                f"Ensemble learning did **not** improve the result here: best ensemble {metric} = {be} vs best single model = {bi}."
            )
    gap = table[table["Train Score"] - table[metric] > 0.1]["Model"].tolist()
    if gap:
        st.caption(
            f"Possible overfitting (train score much higher than test): {', '.join(gap)}."
        )

    # Details for one model
    st.subheader("Model details")
    name = st.selectbox("Choose a model", table["Model"].tolist())
    entry = ml["results"][name]
    y_test, pred = ml["y_test"], entry["pred"]
    left, right = st.columns(2)

    if task == "Classification":
        with left:
            st.markdown("**Classification report**")
            st.code(
                classification_report(y_test, pred, zero_division=0), language="text"
            )
        with right:
            labels = sorted(y_test.unique().tolist(), key=str)
            cm = confusion_matrix(y_test, pred, labels=labels)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=labels,
                yticklabels=labels,
                ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion matrix")
            show_fig(fig, f"cm_{name}")
        if "score" in entry:
            classes = list(entry["pipeline"].named_steps["model"].classes_)
            fpr, tpr, _ = roc_curve(y_test == classes[1], entry["score"])
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, label=f"AUC = {entry['row']['AUC']}")
            ax.plot([0, 1], [0, 1], "k--")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC curve")
            ax.legend()
            show_fig(fig, f"roc_{name}")
    else:
        with left:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(y_test, pred, alpha=0.4)
            lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
            ax.plot(lims, lims, "r--")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title("Actual vs predicted")
            show_fig(fig, f"avp_{name}")
        with right:
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.histplot(y_test - pred, kde=True, ax=ax)
            ax.set_title("Residuals (actual - predicted)")
            show_fig(fig, f"resid_{name}")

    if "importance" in entry:
        imp = entry["importance"].head(15)
        fig, ax = plt.subplots(figsize=(7, max(3, len(imp) * 0.3)))
        imp.iloc[::-1].plot(kind="barh", ax=ax, color="seagreen")
        ax.set_title("Top feature importances")
        show_fig(fig, f"imp_{name}")


def make_bundle(ml, name):
    """Everything needed to reuse one trained model later (saved as .joblib)."""
    row = ml["table"][ml["table"]["Model"] == name].iloc[0].to_dict()
    return {
        "pipeline": ml["results"][name]["pipeline"],
        "model_name": name,
        "task": ml["task"],
        "target": ml["target"],
        "features": ml["features"],
        "num_cols": ml["num_cols"],
        "cat_cols": ml["cat_cols"],
        "defaults": ml["defaults"],
        "choices": ml["choices"],
        "metrics": row,
    }


def bundle_bytes(bundle) -> bytes:
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    return buf.getvalue()


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text)


def model_save_ui(ml):
    st.subheader("Save trained models")
    names = ml["table"]["Model"].tolist()
    pick = st.selectbox("Model to save", names, key="save_pick")
    st.download_button(
        f"Download '{pick}' (.joblib)",
        bundle_bytes(make_bundle(ml, pick)),
        f"{safe_name(pick)}.joblib",
        key="save_one",
    )
    if st.checkbox("Prepare a ZIP with ALL trained models", key="save_all_chk"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for n in names:
                z.writestr(f"{safe_name(n)}.joblib", bundle_bytes(make_bundle(ml, n)))
        st.download_button(
            "Download all models (ZIP)",
            buf.getvalue(),
            "all_models.zip",
            "application/zip",
            key="save_zip",
        )
    st.caption(
        "Reload a saved model with 'Load a saved model' at the top of this page, "
        "or in Python: joblib.load('file.joblib')['pipeline'].predict(new_dataframe)"
    )


def model_load_ui():
    with st.expander("Load a saved model (.joblib) and use it for predictions"):
        st.caption(
            "Only load files you saved yourself from this app (joblib files can run code)."
        )
        up = st.file_uploader(
            "Saved model file", type=["joblib"], key="load_model_file"
        )
        if up is None:
            return
        try:
            bundle = joblib.load(io.BytesIO(up.getvalue()))
        except Exception as e:
            st.error(f"Could not load the file: {e}")
            return
        needed = [
            "pipeline",
            "features",
            "target",
            "task",
            "num_cols",
            "defaults",
            "choices",
        ]
        if not isinstance(bundle, dict) or any(k not in bundle for k in needed):
            st.error(
                "This file was not saved by the Train page (or by an older version). Train and save the model again."
            )
            return
        st.success(
            f"Loaded '{bundle.get('model_name', 'model')}' ({bundle['task']}, target = {bundle['target']})."
        )
        if bundle.get("metrics"):
            st.dataframe(pd.DataFrame([bundle["metrics"]]))
        prediction_ui(bundle, prefix="loaded")


def prediction_ui(bundle, prefix="pred"):
    """Predict with a model bundle: typed values or an uploaded file."""
    pipe, features, target = bundle["pipeline"], bundle["features"], bundle["target"]

    st.markdown("**Option 1 – enter values**")
    cols = st.columns(3)
    values = {}
    for i, f in enumerate(features):
        with cols[i % 3]:
            if f in bundle["num_cols"]:
                values[f] = st.number_input(
                    f, value=bundle["defaults"][f], key=f"{prefix}_in_{f}"
                )
            else:
                values[f] = st.selectbox(
                    f, bundle["choices"][f], key=f"{prefix}_in_{f}"
                )
    if st.button("Predict", key=f"{prefix}_btn"):
        row = pd.DataFrame([values])
        st.success(f"Predicted {target}: **{pipe.predict(row)[0]}**")
        model = pipe.named_steps["model"]
        if bundle["task"] == "Classification" and hasattr(model, "predict_proba"):
            probs = pd.DataFrame(
                [model.predict_proba(pipe.named_steps["prep"].transform(row))[0]],
                columns=model.classes_,
            )
            st.dataframe(probs.round(3))

    st.markdown("**Option 2 – upload a new file**")
    up = st.file_uploader(
        "CSV/Excel with the same feature columns",
        type=["csv", "xlsx", "xls"],
        key=f"{prefix}_file",
    )
    if up is not None:
        new = load_dataset(up.getvalue(), up.name)
        missing = [c for c in features if c not in new.columns]
        if missing:
            st.error(f"Missing columns in the file: {missing}")
        else:
            out = new.copy()
            out[f"Predicted_{target}"] = pipe.predict(new[features])
            st.dataframe(out.head(50))
            st.download_button(
                "Download predictions (CSV)",
                to_csv_bytes(out),
                "predictions.csv",
                "text/csv",
                key=f"{prefix}_dl",
            )


def clustering_ui(df):
    num, _, _ = split_cols(df)
    if len(num) < 2:
        st.info("Clustering needs at least 2 numeric columns.")
        return
    feats = st.multiselect("Numeric features to cluster", num, default=num[:6])
    algo = st.selectbox(
        "Algorithm", ["K-Means", "DBSCAN", "Hierarchical (Agglomerative)"]
    )
    if algo == "DBSCAN":
        p1, p2 = st.columns(2)
        eps = p1.slider("eps (neighbourhood radius)", 0.1, 5.0, 0.8, 0.1)
        min_samples = p2.slider("min_samples", 2, 20, 5)
    else:
        k = st.slider("Number of clusters", 2, 10, 3)
    if len(feats) < 2 or not st.button("Run clustering", type="primary"):
        return

    data = df[feats].dropna()
    X = StandardScaler().fit_transform(
        data
    )  # clustering is distance-based, so we scale first
    if algo == "K-Means":
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    elif algo == "DBSCAN":
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    else:
        labels = AgglomerativeClustering(n_clusters=k).fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Clusters found", n_clusters)
    if n_clusters >= 2 and (labels != -1).sum() > n_clusters:
        mask = labels != -1
        sil = silhouette_score(
            X[mask],
            labels[mask],
            sample_size=min(5000, int(mask.sum())),
            random_state=42,
        )
        c2.metric("Silhouette (higher is better)", f"{sil:.3f}")
        c3.metric(
            "Davies-Bouldin (lower is better)",
            f"{davies_bouldin_score(X[mask], labels[mask]):.3f}",
        )
    else:
        st.warning(
            "Need at least 2 clusters to compute quality scores. For DBSCAN try a different eps."
        )

    pcs = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        x=pcs[:, 0],
        y=pcs[:, 1],
        hue=labels.astype(str),
        palette="tab10",
        alpha=0.7,
        ax=ax,
    )
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Clusters (2D PCA projection)")
    show_fig(fig, "clusters_pca")

    result = data.copy()
    result["Cluster"] = labels
    st.markdown("**Cluster profile (mean of each feature)**")
    st.dataframe(
        result.groupby("Cluster")[feats]
        .mean()
        .round(3)
        .assign(Size=result["Cluster"].value_counts().sort_index())
    )

    if algo == "K-Means":
        with st.expander("Choose k: silhouette score for k = 2..10"):
            ks = list(range(2, 11))
            scores = [
                silhouette_score(
                    X,
                    KMeans(n_clusters=i, n_init=10, random_state=42).fit_predict(X),
                    sample_size=min(3000, len(X)),
                    random_state=42,
                )
                for i in ks
            ]
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(ks, scores, marker="o")
            ax.set_xlabel("k")
            ax.set_ylabel("Silhouette")
            show_fig(fig, "kmeans_silhouette")

    st.session_state["cluster_summary"] = (
        f"{algo}: {n_clusters} clusters on {', '.join(feats)}."
    )


# =====================================================================
# Page 8: Export
# =====================================================================
def build_report(df) -> str:
    lines = [
        "# Data Analysis Report",
        f"Dataset: {st.session_state['dataset_name']}",
        f"Original shape: {st.session_state['raw_df'].shape[0]:,} rows x {st.session_state['raw_df'].shape[1]} columns",
        f"Current shape: {df.shape[0]:,} rows x {df.shape[1]} columns",
        f"Missing cells: {int(df.isna().sum().sum()):,}",
        f"Duplicate rows: {int(df.duplicated().sum()):,}",
        "",
        "## Steps applied (cleaning & preprocessing)",
    ]
    lines += [f"- {m}" for m in st.session_state["logs"]]
    num, cat, _ = split_cols(df)
    lines += [
        "",
        "## Columns",
        f"Numeric: {', '.join(num) or 'none'}",
        f"Categorical: {', '.join(cat) or 'none'}",
    ]
    if num:
        lines += [
            "",
            "## Descriptive statistics (numeric)",
            df[num].describe().T.round(3).to_string(),
        ]
    ml = st.session_state.get("ml")
    if ml:
        best = ml["table"].iloc[0]
        lines += [
            "",
            f"## Machine learning ({ml['task']}, target = {ml['target']})",
            ml["table"].to_string(index=False),
            "",
            f"Best model: {best['Model']} ({ml['main_metric']} = {best[ml['main_metric']]})",
        ]
    if st.session_state.get("cluster_summary"):
        lines += ["", "## Clustering", st.session_state["cluster_summary"]]
    return "\n".join(lines)


def page_export(df):
    st.header("Export & Download")
    base = st.session_state["dataset_name"].rsplit(".", 1)[0]
    num, cat, _ = split_cols(df)

    # ---- 1. Data ----
    st.subheader("1. Cleaned / processed data")
    c1, c2 = st.columns(2)
    c1.download_button(
        "Cleaned dataset (CSV)",
        to_csv_bytes(df),
        f"{base}_cleaned.csv",
        "text/csv",
        key="exp_csv",
    )
    try:
        c2.download_button(
            "Cleaned dataset (Excel)",
            to_excel_bytes(df),
            f"{base}_cleaned.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="exp_xlsx",
        )
    except Exception as e:
        c2.warning(f"Excel export failed ({e}). Use the CSV instead.")

    # ---- 2. Analysis results ----
    st.subheader("2. Analysis results & report")
    quality = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing": df.isna().sum().values,
            "Missing (%)": (df.isna().mean() * 100).round(2).values,
            "Unique Values": df.nunique().values,
        }
    )
    a1, a2, a3, a4 = st.columns(4)
    a1.download_button(
        "Data quality (CSV)",
        to_csv_bytes(quality),
        f"{base}_data_quality.csv",
        "text/csv",
        key="exp_quality",
    )
    if num:
        a2.download_button(
            "Statistics (CSV)",
            df[num]
            .describe()
            .T.round(4)
            .reset_index()
            .to_csv(index=False)
            .encode("utf-8"),
            f"{base}_statistics.csv",
            "text/csv",
            key="exp_stats",
        )
    if len(num) >= 2:
        a3.download_button(
            "Correlation (CSV)",
            df[num].corr().round(4).reset_index().to_csv(index=False).encode("utf-8"),
            f"{base}_correlation.csv",
            "text/csv",
            key="exp_corr",
        )
    a4.download_button(
        "Full report (Markdown)",
        build_report(df).encode("utf-8"),
        f"{base}_report.md",
        "text/markdown",
        key="exp_report",
    )

    # ---- 3. Charts ----
    st.subheader("3. Charts")
    figs = st.session_state.get("figures", {})
    if figs:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, png in figs.items():
                z.writestr(f"{name}.png", png)
        st.download_button(
            f"All generated charts ({len(figs)} PNG files, ZIP)",
            buf.getvalue(),
            f"{base}_charts.zip",
            "application/zip",
            key="exp_charts",
        )
    else:
        st.info(
            "No charts yet. Charts you open in other sections are collected here automatically."
        )

    # ---- 4. Models ----
    st.subheader("4. Model results & trained models")
    ml = st.session_state.get("ml")
    if ml:
        st.download_button(
            "Model evaluation results (CSV)",
            to_csv_bytes(ml["table"]),
            f"{base}_model_results.csv",
            "text/csv",
            key="exp_results",
        )
        pick = st.selectbox(
            "Trained model to save", ml["table"]["Model"].tolist(), key="exp_pick"
        )
        st.download_button(
            f"Download '{pick}' (.joblib)",
            bundle_bytes(make_bundle(ml, pick)),
            f"{base}_{safe_name(pick)}.joblib",
            key="exp_model",
        )
        st.caption(
            "Reload it in the Machine Learning section with 'Load a saved model'."
        )
    else:
        st.info(
            "Train models in the Machine Learning section to export results and models."
        )


# =====================================================================
# Main app
# =====================================================================
PAGES = {
    "Dashboard": page_dashboard,
    "Data Explorer": page_explorer,
    "Data Cleaning": page_cleaning,
    "Exploratory Data Analysis": page_eda,
    "Visualization": page_viz,
    "Data Preprocessing": page_preprocessing,
    "Machine Learning": page_ml,
    "Export & Download": page_export,
}


def main():
    st.set_page_config(page_title="Universal Data Analysis Studio", layout="wide")
    st.title("Universal Data Analysis & Machine Learning Studio")

    with st.sidebar:
        uploaded = st.file_uploader(
            "Upload dataset (CSV / Excel)", type=["csv", "xlsx", "xls"]
        )

    if uploaded is None:
        st.info("Upload a CSV or Excel file from the sidebar to start.")
        st.stop()

    # Load a new file into session state (only when the file changes)
    sig = f"{uploaded.name}_{uploaded.size}"
    if st.session_state.get("sig") != sig:
        raw = load_dataset(uploaded.getvalue(), uploaded.name)
        st.session_state.clear()
        st.session_state.update(
            sig=sig,
            dataset_name=uploaded.name,
            raw_df=raw.copy(),
            df=raw.copy(),
            history=[],
            logs=[
                f"Loaded '{uploaded.name}' ({raw.shape[0]:,} rows x {raw.shape[1]} cols)."
            ],
        )

    df = st.session_state["df"]

    with st.sidebar:
        page = st.radio("Section", list(PAGES.keys()))
        b1, b2 = st.columns(2)
        if b1.button("Undo", disabled=not st.session_state["history"]):
            st.session_state["df"] = st.session_state["history"].pop()
            st.session_state["logs"].append("Undid last step.")
            st.rerun()
        if b2.button("Reset"):
            st.session_state["df"] = st.session_state["raw_df"].copy()
            st.session_state["history"] = []
            st.session_state["logs"] = ["Reset to original data."]
            st.session_state.pop("ml", None)
            st.rerun()
        st.divider()
        st.subheader("History")
        for entry in reversed(st.session_state["logs"][-12:]):
            st.caption(f"• {entry}")

    PAGES[page](df)


if __name__ == "__main__":
    main()
