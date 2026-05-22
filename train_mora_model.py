import argparse
import io
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


AHORRO_PATTERNS = ("DatsSabanaAhorro*.csv",)
TRANSACCION_PATTERNS = ("Trns*.csv",)
CREDITO_PATTERNS = (
    "DataSabanaCred*.csv",
    "DataSabanaCred*.xls",
    "DataSabanaCred*.xlsx",
    "DatsSabanaCred*.csv",
    "DatsSabanaCred*.xls",
    "DatsSabanaCred*.xlsx",
    "*Cred*.csv",
    "*Cred*.xls",
    "*Cred*.xlsx",
)

CLIENTE_CANDIDATES = (
    "cliente",
    "v_ah_cliente",
    "v_cl_cliente",
    "codigo_cliente",
    "cod_cliente",
    "id_cliente",
    "identificacion",
    "cedula",
)

NUMERIC_RE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
TRANSACCION_RE = re.compile(
    rf"^(?P<fecha_trn>[^,]+),(?P<signo_nc_nd>[CD]),"
    rf"(?P<valor_trn>{NUMERIC_RE}),"
    rf"(?P<cuenta>\d+(?:\.0)?),(?P<cliente>\d+(?:\.0)?),"
    rf"(?P<causal_trn>[^,]*),(?P<correccion>[A-Z]),"
    rf"(?P<saldo_contable>{NUMERIC_RE}),(?P<saldo_disponible>{NUMERIC_RE})$"
)

AHORRO_RE = re.compile(
    rf"^(?P<fecha_proceso>[^,]+),"
    rf"(?P<v_ah_cliente>\d+(?:\.0)?),(?P<v_ah_cuenta>\d+(?:\.0)?),"
    rf"(?P<v_ah_nombre>[^,]*),(?P<fecha_aper>[^,]*),(?P<fecha_ultmov>[^,]*),"
    rf"(?P<oficina_cta>[^,]*),(?P<estado_cta>[^,]*),(?P<prod_bancario>[^,]*),"
    rf"(?P<saldo_disponible>{NUMERIC_RE}),(?P<monto_bloq>{NUMERIC_RE}),"
    rf"(?P<ult_tasa_int>{NUMERIC_RE}),(?P<tiene_bloqueos>{NUMERIC_RE}),"
    rf"(?P<bloqueo_encaje>{NUMERIC_RE}),(?P<v24h>{NUMERIC_RE}),"
    rf"(?P<val_de_creditos>{NUMERIC_RE}),(?P<val_de_debitos>{NUMERIC_RE}),"
    rf"(?P<fecha_ult_capi>[^,]*),(?P<tipo_cuenta>[^,]*),"
    rf"(?P<cooplinea>{NUMERIC_RE}),(?P<tarjetas>{NUMERIC_RE}),(?P<credito>{NUMERIC_RE}),"
    rf"(?P<v_fecha_nac>[^,]*),(?P<edad>{NUMERIC_RE}),"
    rf"(?P<nacionalidad>[^,]*),(?P<certificadosvalor>{NUMERIC_RE}),"
    rf"(?P<ingresos>{NUMERIC_RE}),(?P<egresos>{NUMERIC_RE}),"
    rf"(?P<menor_edad>{NUMERIC_RE}),(?P<sexo>[^,]*),(?P<estado_civil>[^,]*),"
    rf"(?P<fecha_actualizacion>[^,]*),"
    rf"(?P<v12h>{NUMERIC_RE}),(?P<v48h>{NUMERIC_RE}),(?P<v72h_difer>{NUMERIC_RE}),"
    rf"(?P<int_hoy>{NUMERIC_RE}),(?P<int_acumulado>{NUMERIC_RE}),"
    rf"(?P<saldo_int_decim>{NUMERIC_RE})$"
)


def find_files(data_dir: Path, patterns: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(data_dir.glob(pattern))
    return sorted(set(files))


def clean_column_name(value: str) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace(".", "")
        .replace("-", "_")
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    return df


def read_csv_fix_thousands(path: Path) -> pd.DataFrame:
    # The source CSVs use comma both as delimiter and thousands separator.
    # Removing only numeric thousands commas restores a valid CSV layout.
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        text = THOUSANDS_COMMA_RE.sub("", handle.read())
    return normalize_columns(pd.read_csv(io.StringIO(text), low_memory=False))


def clean_number(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return value
    text = str(value).strip()
    if text == "":
        return np.nan
    return pd.to_numeric(text.replace(",", ""), errors="coerce")


def to_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype("string").str.replace(",", "", regex=False).str.strip()
    cleaned = cleaned.mask(cleaned.eq(""))
    return pd.to_numeric(cleaned, errors="coerce")


def clean_id_series(series: pd.Series) -> pd.Series:
    return to_numeric_series(series).astype("Int64")


def parse_date_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    parsed = pd.to_datetime(cleaned, format="%b %d %Y %I:%M%p", errors="coerce")
    if parsed.notna().any():
        return parsed
    return pd.to_datetime(cleaned, errors="coerce")


def mode_or_nan(series: pd.Series):
    series = series.dropna()
    if series.empty:
        return np.nan
    mode = series.mode()
    return mode.iloc[0] if not mode.empty else series.iloc[-1]


def last_non_null(series: pd.Series):
    series = series.dropna()
    return series.iloc[-1] if not series.empty else np.nan


def infer_client_column(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    for candidate in CLIENTE_CANDIDATES:
        if candidate in columns:
            return candidate
    for col in columns:
        normalized = clean_column_name(col)
        if "cliente" in normalized or normalized in {"cedula", "identificacion"}:
            return col
    raise ValueError(
        "No se pudo identificar la columna de cliente. "
        f"Columnas disponibles: {columns[:30]}"
    )


def parse_ahorro_file(path: Path) -> tuple[pd.DataFrame, int, list[str]]:
    rows = []
    bad_count = 0
    bad_examples: list[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        header = next(handle, None)
        for line in handle:
            line = line.strip()
            if not line:
                continue
            match = AHORRO_RE.match(line)
            if not match:
                bad_count += 1
                if len(bad_examples) < 5:
                    bad_examples.append(line)
                continue
            row = match.groupdict()
            row["source_file"] = path.name
            rows.append(row)
    return pd.DataFrame(rows), bad_count, bad_examples


def read_ahorro_files(files: list[Path]) -> pd.DataFrame:
    frames = []
    for path in files:
        df = read_csv_fix_thousands(path)
        df["source_file"] = path.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No se encontraron archivos DatsSabanaAhorro*.csv")
    df = pd.concat(frames, ignore_index=True)
    df["cliente_id"] = clean_id_series(df["v_ah_cliente"])
    for col in ("fecha_proceso", "fecha_aper", "fecha_ultmov", "fecha_actualizacion"):
        if col in df.columns:
            df[col] = parse_date_series(df[col])
    return df


def aggregate_ahorro(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "saldo_disponible",
        "monto_bloq",
        "ult_tasa_int",
        "tiene_bloqueos",
        "bloqueo_encaje",
        "v24h",
        "val_de_creditos",
        "val_de_debitos",
        "cooplinea",
        "tarjetas",
        "credito",
        "edad",
        "certificadosvalor",
        "ingresos",
        "egresos",
        "menor_edad",
        "v12h",
        "v48h",
        "v72h_difer",
        "int_hoy",
        "int_acumulado",
        "saldo_int_decim",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = to_numeric_series(df[col])

    df = df.dropna(subset=["cliente_id"]).sort_values(["cliente_id", "fecha_proceso"])
    grouped = df.groupby("cliente_id", sort=False)

    features = grouped.size().to_frame("ahorro_registros")
    if "v_ah_cuenta" in df.columns:
        features["ahorro_cuentas_unicas"] = grouped["v_ah_cuenta"].nunique()
    if "fecha_proceso" in df.columns:
        features["ahorro_meses_observados"] = grouped["fecha_proceso"].nunique()

    existing_numeric = [col for col in numeric_cols if col in df.columns]
    if existing_numeric:
        numeric_features = grouped[existing_numeric].agg(["last", "mean", "max", "min"])
        numeric_features.columns = [f"{col}_{stat}" for col, stat in numeric_features.columns]
        features = features.join(numeric_features)

    if "saldo_disponible" in df.columns:
        first_last = grouped["saldo_disponible"].agg(["first", "last"])
        features["saldo_disponible_delta"] = first_last["last"] - first_last["first"]

    if "estado_cta" in df.columns:
        estado = df["estado_cta"].astype(str).str.upper()
        df["estado_activa"] = (estado == "A").astype(int)
        features["estado_activa_rate"] = df.groupby("cliente_id", sort=False)["estado_activa"].mean()

    categorical_cols = [
        col
        for col in ("oficina_cta", "estado_cta", "prod_bancario", "tipo_cuenta", "nacionalidad", "sexo", "estado_civil")
        if col in df.columns
    ]
    if categorical_cols:
        categorical_features = grouped[categorical_cols].last()
        categorical_features.columns = [f"{col}_last" for col in categorical_features.columns]
        features = features.join(categorical_features)

    return features.reset_index()


def parse_transaccion_file(path: Path) -> tuple[pd.DataFrame, int, list[str]]:
    rows = []
    bad_count = 0
    bad_examples: list[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        header = next(handle, None)
        for line in handle:
            line = line.strip()
            if not line:
                continue
            match = TRANSACCION_RE.match(line)
            if not match:
                bad_count += 1
                if len(bad_examples) < 5:
                    bad_examples.append(line)
                continue
            row = match.groupdict()
            row["source_file"] = path.name
            rows.append(row)
    return pd.DataFrame(rows), bad_count, bad_examples


def read_transaccion_files(files: list[Path]) -> pd.DataFrame:
    frames = []
    for path in files:
        df = read_csv_fix_thousands(path)
        df["source_file"] = path.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No se encontraron archivos Trns*.csv")
    df = pd.concat(frames, ignore_index=True)

    df["cliente_id"] = clean_id_series(df["cliente"])
    df["fecha_trn"] = parse_date_series(df["fecha_trn"])
    for col in ("valor_trn", "saldo_contable", "saldo_disponible", "cuenta", "causal_trn"):
        df[col] = to_numeric_series(df[col])
    df["es_credito_trn"] = (df["signo_nc_nd"] == "C").astype(int)
    df["es_debito_trn"] = (df["signo_nc_nd"] == "D").astype(int)
    df["es_correccion"] = (df["correccion"].astype(str).str.upper() != "N").astype(int)
    return df


def aggregate_transacciones(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["cliente_id"]).sort_values(["cliente_id", "fecha_trn"])
    grouped = df.groupby("cliente_id", sort=False)
    features = grouped.size().to_frame("trn_count")
    features["trn_count"] = grouped.size()
    features["trn_dias_activos"] = grouped["fecha_trn"].nunique()
    features["trn_cuentas_unicas"] = grouped["cuenta"].nunique()
    features["trn_causales_unicas"] = grouped["causal_trn"].nunique()
    features["trn_correcciones"] = grouped["es_correccion"].sum()

    for signo, name in (("C", "credito"), ("D", "debito")):
        subset = df[df["signo_nc_nd"] == signo]
        by_client = subset.groupby("cliente_id")["valor_trn"]
        features[f"trn_{name}_count"] = subset.groupby("cliente_id").size()
        features[f"trn_{name}_sum"] = by_client.sum()
        features[f"trn_{name}_mean"] = by_client.mean()
        features[f"trn_{name}_max"] = by_client.max()

    features["trn_credito_sum"] = features["trn_credito_sum"].fillna(0)
    features["trn_debito_sum"] = features["trn_debito_sum"].fillna(0)
    features["trn_neto_sum"] = features["trn_credito_sum"] - features["trn_debito_sum"]
    features["trn_debito_credito_ratio"] = features["trn_debito_sum"] / (
        features["trn_credito_sum"].replace(0, np.nan)
    )

    for col in ("saldo_contable", "saldo_disponible"):
        by_client = grouped[col]
        features[f"trn_{col}_last"] = by_client.last()
        features[f"trn_{col}_mean"] = by_client.mean()
        features[f"trn_{col}_min"] = by_client.min()

    return features.reset_index()


def read_credit_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return normalize_columns(pd.read_csv(path, low_memory=False))
    if suffix in {".xls", ".xlsx"}:
        try:
            return normalize_columns(pd.read_excel(path))
        except ImportError as exc:
            raise ImportError(
                "Para leer archivos Excel instala el lector correspondiente: "
                "`pip install xlrd openpyxl`."
            ) from exc
    raise ValueError(f"Formato de credito no soportado: {path}")


def read_credit_files(files: list[Path]) -> pd.DataFrame:
    frames = []
    for path in files:
        df = read_credit_file(path)
        df["source_file"] = path.name
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def detect_target(df: pd.DataFrame, days_threshold: int) -> tuple[pd.Series, str]:
    exact_candidates = [
        "mora",
        "en_mora",
        "target",
        "label",
        "default",
        "mora_30",
        "mora30",
        "cliente_en_mora",
    ]
    for col in exact_candidates:
        if col in df.columns:
            values = to_numeric_series(df[col])
            if values.notna().any():
                return (values > 0).astype(int), col

    day_cols = [
        c
        for c in df.columns
        if ("mora" in c or "venc" in c) and ("dia" in c or "dias" in c)
    ]
    for col in day_cols:
        values = to_numeric_series(df[col])
        if values.notna().any():
            return (values >= days_threshold).astype(int), f"{col}>={days_threshold}"

    amount_cols = [
        c
        for c in df.columns
        if any(token in c for token in ("saldo_venc", "capital_venc", "valor_venc", "vencido", "mora"))
    ]
    for col in amount_cols:
        values = to_numeric_series(df[col])
        if values.notna().any() and values.max(skipna=True) > 0:
            return (values > 0).astype(int), f"{col}>0"

    status_cols = [c for c in df.columns if any(token in c for token in ("estado", "calificacion", "status"))]
    for col in status_cols:
        text = df[col].astype(str).str.lower()
        mask = text.str.contains("mora|venc|cast|jud", regex=True, na=False)
        if mask.any():
            return mask.astype(int), f"{col} contiene mora/venc/cast/jud"

    raise ValueError(
        "No se pudo detectar la etiqueta de mora en la sabana de credito. "
        "Indica la columna con --target-column."
    )


def build_labels(credit_df: pd.DataFrame, target_column: str | None, days_threshold: int) -> pd.DataFrame:
    if credit_df.empty:
        return pd.DataFrame()

    client_col = infer_client_column(credit_df)
    labels = pd.DataFrame()
    labels["cliente_id"] = clean_id_series(credit_df[client_col])

    if target_column:
        col = clean_column_name(target_column)
        if col not in credit_df.columns:
            raise ValueError(f"No existe --target-column={target_column}. Columnas: {list(credit_df.columns)}")
        values = to_numeric_series(credit_df[col])
        labels["target_mora"] = (values >= days_threshold).astype(int)
        source = f"{col}>={days_threshold}"
    else:
        target, source = detect_target(credit_df, days_threshold)
        labels["target_mora"] = target

    labels = labels.dropna(subset=["cliente_id"])
    labels = labels.groupby("cliente_id", as_index=False)["target_mora"].max()
    print(f"Etiqueta detectada: {source}")
    print(f"Distribucion target_mora: {labels['target_mora'].value_counts(dropna=False).to_dict()}")
    return labels


def build_feature_table(data_dir: Path) -> pd.DataFrame:
    ahorro_files = find_files(data_dir, AHORRO_PATTERNS)
    transaccion_files = find_files(data_dir, TRANSACCION_PATTERNS)

    print(f"Archivos ahorro: {[p.name for p in ahorro_files]}", flush=True)
    print(f"Archivos transacciones: {[p.name for p in transaccion_files]}", flush=True)

    print("Leyendo ahorro...", flush=True)
    ahorro = read_ahorro_files(ahorro_files)
    print(f"Ahorro filas: {len(ahorro):,}. Agregando variables...", flush=True)
    ahorro_features = aggregate_ahorro(ahorro)
    print(f"Variables ahorro: {ahorro_features.shape}", flush=True)

    print("Leyendo transacciones...", flush=True)
    transacciones = read_transaccion_files(transaccion_files)
    print(f"Transacciones filas: {len(transacciones):,}. Agregando variables...", flush=True)
    trn_features = aggregate_transacciones(transacciones)
    print(f"Variables transacciones: {trn_features.shape}", flush=True)

    features = ahorro_features.merge(trn_features, on="cliente_id", how="outer")
    return features


def train_model(dataset: pd.DataFrame, output_dir: Path) -> None:
    dataset = dataset.dropna(subset=["target_mora"]).copy()
    dataset["target_mora"] = dataset["target_mora"].astype(int)
    if dataset["target_mora"].nunique() < 2:
        raise ValueError("La etiqueta target_mora tiene una sola clase; no se puede entrenar un clasificador.")

    y = dataset["target_mora"]
    X = dataset.drop(columns=["target_mora", "cliente_id"], errors="ignore")

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "positive_rate_total": float(y.mean()),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "average_precision": float(average_precision_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / "modelo_mora.joblib")
    dataset.to_csv(output_dir / "dataset_modelo_mora.csv", index=False)
    with (output_dir / "metricas_modelo_mora.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)

    print("Modelo guardado en:", output_dir / "modelo_mora.joblib")
    print("Metricas guardadas en:", output_dir / "metricas_modelo_mora.json")
    print(json.dumps({k: metrics[k] for k in ("roc_auc", "average_precision", "positive_rate_total")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena un modelo predictivo de mora.")
    parser.add_argument("--data-dir", default=".", help="Carpeta donde estan los CSV/XLS.")
    parser.add_argument("--output-dir", default="outputs", help="Carpeta de artefactos.")
    parser.add_argument(
        "--target-column",
        default=None,
        help="Columna de la sabana de credito que representa mora/dias de mora.",
    )
    parser.add_argument(
        "--days-threshold",
        type=int,
        default=1,
        help="Umbral de dias para considerar mora cuando la etiqueta es numerica.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = build_feature_table(data_dir)
    features.to_csv(output_dir / "features_sin_etiqueta.csv", index=False)
    print("Features sin etiqueta guardadas en:", output_dir / "features_sin_etiqueta.csv")

    credit_files = find_files(data_dir, CREDITO_PATTERNS)
    print(f"Archivos credito: {[p.name for p in credit_files]}")
    if not credit_files:
        print(
            "No se encontraron sabanas de credito. "
            "Agrega DataSabanaCred*.xls/csv al workspace para poder crear target_mora y entrenar."
        )
        return

    credit_df = read_credit_files(credit_files)
    labels = build_labels(credit_df, args.target_column, args.days_threshold)
    dataset = features.merge(labels, on="cliente_id", how="inner")
    if dataset.empty:
        raise ValueError("No hubo cruce entre clientes de features y sabana de credito.")

    train_model(dataset, output_dir)


if __name__ == "__main__":
    main()
