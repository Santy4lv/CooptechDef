import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict


BAND_ORDER = ["Bajo", "Medio", "Alto", "Crítico"]

PROBABILITY_BANDS = [
    (0.75, "Crítico"),
    (0.50, "Alto"),
    (0.25, "Medio"),
    (0.00, "Bajo"),
]

AMOUNT_BANDS = [
    (10_000, "Crítico"),
    (3_000, "Alto"),
    (500, "Medio"),
    (0, "Bajo"),
]


def _band_from_thresholds(value: float, thresholds) -> str:
    for threshold, label in thresholds:
        if value >= threshold:
            return label
    return "Bajo"


def probability_band(probability: float) -> str:
    return _band_from_thresholds(probability, PROBABILITY_BANDS)


def amount_band(amount: float) -> str:
    return _band_from_thresholds(amount, AMOUNT_BANDS)


def combine_bands(prob_label: str, amount_label: str) -> str:
    # The final band is limited by the weaker signal of the two criteria,
    # so high probability with negligible exposure does not become Crítico.
    return BAND_ORDER[min(BAND_ORDER.index(prob_label), BAND_ORDER.index(amount_label))]


def read_credit_files(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("DataSabanaCred*.xls")) + sorted(data_dir.glob("DataSabanaCred*.xlsx"))
    if not files:
        return pd.DataFrame()

    frames = []
    for file in files:
        df = pd.read_excel(file)
        df.columns = [str(c).strip().lower() for c in df.columns]
        df["source_file"] = file.name
        frames.append(df)
    credit = pd.concat(frames, ignore_index=True)
    credit["qy_fechaproc"] = pd.to_datetime(credit.get("qy_fechaproc"), errors="coerce")
    credit = credit.sort_values(["nro_cliente", "qy_fechaproc"])
    latest = credit.groupby("nro_cliente", as_index=False).last()
    latest = latest.rename(columns={"nro_cliente": "cliente_id"})
    return latest


def money(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


ACTION_LABELS = {
    "Crítico": "Contacto preventivo inmediato",
    "Alto": "Seguimiento en 48 horas",
    "Medio": "Monitoreo semanal",
    "Bajo": "Mantener observación",
}


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_pct(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def build_analytics(scored: pd.DataFrame) -> dict:
    total = len(scored)
    monto_por_banda = (
        scored.groupby("clasificacion")["monto_estimado_en_riesgo"].sum().round(2).to_dict()
    )

    acciones_serie = scored["clasificacion"].map(ACTION_LABELS).fillna("Mantener observación")
    acciones_recomendadas = acciones_serie.value_counts().to_dict()

    oficinas_top = []
    if "nro_oficina" in scored.columns:
        oficinas = (
            scored.assign(
                criticos=(scored["clasificacion"] == "Crítico").astype(int),
                altos=(scored["clasificacion"] == "Alto").astype(int),
            )
            .groupby("nro_oficina", dropna=True)
            .agg(
                clientes=("cliente_id", "count"),
                monto_riesgo=("monto_estimado_en_riesgo", "sum"),
                saldo_vencido=("saldo_vencido", "sum"),
                criticos=("criticos", "sum"),
                altos=("altos", "sum"),
                probabilidad_promedio=("probabilidad_mora", "mean"),
            )
            .sort_values("monto_riesgo", ascending=False)
            .reset_index()
        )
        oficinas_top = [
            {
                "oficina": _safe_int(row["nro_oficina"]) if not pd.isna(row["nro_oficina"]) else None,
                "clientes": int(row["clientes"]),
                "monto_riesgo": round(float(row["monto_riesgo"]), 2),
                "saldo_vencido": round(float(row["saldo_vencido"]), 2),
                "criticos": int(row["criticos"]),
                "altos": int(row["altos"]),
                "probabilidad_promedio": round(float(row["probabilidad_promedio"]), 4),
            }
            for _, row in oficinas.iterrows()
        ]

    cartera_por_riesgo = {}
    if "tipo_cartera" in scored.columns:
        cartera = (
            scored.dropna(subset=["tipo_cartera"])
            .groupby(["tipo_cartera", "clasificacion"])["monto_estimado_en_riesgo"]
            .sum()
            .round(2)
            .unstack(fill_value=0.0)
        )
        cartera_por_riesgo = {
            str(producto): {str(banda): float(value) for banda, value in row.items()}
            for producto, row in cartera.iterrows()
        }

    estado_por_banda = {}
    if "estado_op" in scored.columns:
        estado_por_banda = (
            scored.dropna(subset=["estado_op"])
            .groupby("estado_op")["clasificacion"]
            .value_counts()
            .unstack(fill_value=0)
            .to_dict(orient="index")
        )
        estado_por_banda = {
            str(estado): {str(banda): int(value) for banda, value in row.items()}
            for estado, row in estado_por_banda.items()
        }

    criticos = scored[scored["clasificacion"] == "Crítico"]
    bajos = scored[scored["clasificacion"] == "Bajo"]

    insights = []

    if total:
        criticos_pct = _safe_pct(len(criticos), total)
        if not criticos.empty:
            insights.append(
                {
                    "titulo": "Concentración del riesgo crítico",
                    "detalle": (
                        f"{len(criticos):,} socios ({criticos_pct:.1%}) caen en banda Crítica y suman "
                        f"USD {criticos['monto_estimado_en_riesgo'].sum():,.0f} de exposición estimada."
                    ),
                    "metric": f"{criticos_pct:.1%}",
                }
            )

    if "saldo_ahorro" in scored.columns and not criticos.empty and not bajos.empty:
        saldo_crit = criticos["saldo_ahorro"].mean()
        saldo_bajo = bajos["saldo_ahorro"].mean()
        if saldo_bajo and saldo_crit < saldo_bajo:
            ratio = saldo_crit / saldo_bajo if saldo_bajo else 0
            insights.append(
                {
                    "titulo": "El ahorro cae cuando crece el riesgo",
                    "detalle": (
                        f"Saldo de ahorro promedio en Crítico: USD {saldo_crit:,.0f}, vs "
                        f"USD {saldo_bajo:,.0f} en Bajo (≈ {ratio:.0%} del nivel sano)."
                    ),
                    "metric": f"{ratio:.0%}",
                }
            )

    if "transacciones" in scored.columns and not criticos.empty and not bajos.empty:
        trn_crit = criticos["transacciones"].mean()
        trn_bajo = bajos["transacciones"].mean()
        if trn_bajo and trn_crit < trn_bajo:
            diff_pct = 1 - (trn_crit / trn_bajo)
            insights.append(
                {
                    "titulo": "Menos transacciones, más riesgo",
                    "detalle": (
                        f"Los socios Críticos transaccionan en promedio {trn_crit:.1f} veces "
                        f"vs {trn_bajo:.1f} de los Bajos ({diff_pct:.0%} menos actividad)."
                    ),
                    "metric": f"-{diff_pct:.0%}",
                }
            )

    if "creditos" in scored.columns and not criticos.empty and not bajos.empty:
        creditos_crit = criticos["creditos"].mean()
        creditos_bajo = bajos["creditos"].mean()
        if creditos_bajo and creditos_crit < creditos_bajo:
            insights.append(
                {
                    "titulo": "Menos abonos a la cuenta de ahorro",
                    "detalle": (
                        f"Promedio de ingresos a cuentas de ahorro: USD {creditos_crit:,.0f} en Críticos "
                        f"vs USD {creditos_bajo:,.0f} en Bajos."
                    ),
                    "metric": "Señal preventiva",
                }
            )

    if oficinas_top:
        top_oficina = oficinas_top[0]
        total_monto = float(scored["monto_estimado_en_riesgo"].sum())
        if total_monto:
            share = top_oficina["monto_riesgo"] / total_monto
            top3 = oficinas_top[:3]
            top3_monto = sum(row["monto_riesgo"] for row in top3)
            top3_share = top3_monto / total_monto
            insights.append(
                {
                    "titulo": "Riesgo concentrado en pocas oficinas",
                    "detalle": (
                        f"La oficina #{top_oficina['oficina']} acumula USD {top_oficina['monto_riesgo']:,.0f} "
                        f"({share:.1%} del total). Las 3 oficinas con mayor riesgo concentran {top3_share:.1%}."
                    ),
                    "metric": f"Top 3 = {top3_share:.0%}",
                }
            )

    if cartera_por_riesgo:
        producto_monto = {
            producto: sum(bandas.values())
            for producto, bandas in cartera_por_riesgo.items()
        }
        if producto_monto:
            producto_top = max(producto_monto.items(), key=lambda item: item[1])
            total_monto = sum(producto_monto.values())
            share = producto_top[1] / total_monto if total_monto else 0
            insights.append(
                {
                    "titulo": "Producto con mayor exposición",
                    "detalle": (
                        f"La cartera {producto_top[0].title()} concentra USD {producto_top[1]:,.0f} "
                        f"({share:.1%} del riesgo total)."
                    ),
                    "metric": f"{share:.0%}",
                }
            )

    return {
        "monto_por_banda": {str(k): float(v) for k, v in monto_por_banda.items()},
        "acciones_recomendadas": {str(k): int(v) for k, v in acciones_recomendadas.items()},
        "oficinas_top_riesgo": oficinas_top,
        "cartera_por_riesgo": cartera_por_riesgo,
        "estado_por_banda": estado_por_banda,
        "insights": insights,
    }


def build_dashboard_payload(dataset_path: Path, model_path: Path, credit_dir: Path, output_dir: Path) -> None:
    dataset = pd.read_csv(dataset_path, low_memory=False)
    model = joblib.load(model_path)

    X = dataset.drop(columns=["target_mora", "cliente_id"], errors="ignore")
    if "target_mora" in dataset.columns:
        # Out-of-fold predictions avoid the leakage of scoring the same data
        # used to train the model, so probabilities reflect realistic risk
        # instead of memorized labels.
        y = pd.to_numeric(dataset["target_mora"], errors="coerce").fillna(0).astype(int)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_estimator = clone(model)
        probabilities = cross_val_predict(
            cv_estimator, X, y, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
    else:
        probabilities = model.predict_proba(X)[:, 1]

    scored = pd.DataFrame(
        {
            "cliente_id": pd.to_numeric(dataset["cliente_id"], errors="coerce").astype("Int64"),
            "probabilidad_mora": probabilities,
            "banda_probabilidad": [probability_band(p) for p in probabilities],
            "saldo_ahorro": money(dataset.get("saldo_disponible_last", 0)),
            "ingresos": money(dataset.get("ingresos_last", 0)),
            "egresos": money(dataset.get("egresos_last", 0)),
            "edad": money(dataset.get("edad_last", 0)),
            "transacciones": money(dataset.get("trn_count", 0)),
            "debitos": money(dataset.get("trn_debito_sum", 0)),
            "creditos": money(dataset.get("trn_credito_sum", 0)),
            "mora_real_historica": pd.to_numeric(dataset.get("target_mora", 0), errors="coerce").fillna(0).astype(int),
        }
    )

    credit = read_credit_files(credit_dir)
    if not credit.empty:
        keep_cols = [
            "cliente_id",
            "nombres_socio",
            "nro_operacion",
            "nro_oficina",
            "estado_op",
            "tipo_cartera",
            "monto_credito",
            "saldo_capital",
            "saldo_por_vencer",
            "saldo_vencido",
            "dias_mora",
            "nro_cuotas_atra",
            "calificacion",
        ]
        scored = scored.merge(credit[[c for c in keep_cols if c in credit.columns]], on="cliente_id", how="left")
    else:
        scored["nombres_socio"] = scored["cliente_id"].map(lambda value: f"SOCIO {value}")

    scored["nombres_socio"] = scored["nombres_socio"].fillna(scored["cliente_id"].map(lambda value: f"SOCIO {value}"))
    scored["saldo_capital"] = money(scored.get("saldo_capital", 0))
    scored["saldo_por_vencer"] = money(scored.get("saldo_por_vencer", 0))
    scored["saldo_vencido"] = money(scored.get("saldo_vencido", 0))
    scored["monto_credito"] = money(scored.get("monto_credito", 0))
    scored["dias_mora"] = money(scored.get("dias_mora", 0))
    scored["nro_cuotas_atra"] = money(scored.get("nro_cuotas_atra", 0))

    exposure_base = scored["saldo_por_vencer"].where(scored["saldo_por_vencer"] > 0, scored["saldo_capital"])
    scored["monto_estimado_en_riesgo"] = (scored["probabilidad_mora"] * exposure_base).round(2)
    scored["monto_total_alerta"] = (scored["monto_estimado_en_riesgo"] + scored["saldo_vencido"]).round(2)
    scored["banda_monto"] = scored["monto_estimado_en_riesgo"].map(amount_band)
    scored["clasificacion"] = [
        combine_bands(p, m) for p, m in zip(scored["banda_probabilidad"], scored["banda_monto"])
    ]

    scored["_band_rank"] = scored["clasificacion"].map(lambda v: BAND_ORDER.index(v))
    scored = scored.sort_values(
        ["_band_rank", "monto_estimado_en_riesgo", "probabilidad_mora"],
        ascending=[False, False, False],
    ).drop(columns="_band_rank").reset_index(drop=True)
    cutoff = max(1, int(np.ceil(len(scored) * 0.10)))
    scored["top_10_riesgo"] = False
    scored.loc[: cutoff - 1, "top_10_riesgo"] = True

    output_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_dir / "clientes_riesgo.csv", index=False)

    top10 = scored[scored["top_10_riesgo"]]
    summary = {
        "total_clientes": int(len(scored)),
        "clientes_top_10": int(len(top10)),
        "monto_estimado_top_10": float(top10["monto_estimado_en_riesgo"].sum()),
        "monto_alerta_top_10": float(top10["monto_total_alerta"].sum()),
        "probabilidad_promedio": float(scored["probabilidad_mora"].mean()),
        "distribucion": scored["clasificacion"].value_counts().to_dict(),
        "umbrales": {
            "probabilidad": {label: threshold for threshold, label in PROBABILITY_BANDS},
            "monto": {label: threshold for threshold, label in AMOUNT_BANDS},
        },
    }

    summary.update(build_analytics(scored))

    display_cols = [
        "cliente_id",
        "nombres_socio",
        "probabilidad_mora",
        "clasificacion",
        "banda_probabilidad",
        "banda_monto",
        "top_10_riesgo",
        "monto_estimado_en_riesgo",
        "monto_total_alerta",
        "saldo_capital",
        "saldo_por_vencer",
        "saldo_vencido",
        "dias_mora",
        "nro_cuotas_atra",
        "calificacion",
        "nro_oficina",
        "estado_op",
        "tipo_cartera",
        "saldo_ahorro",
        "ingresos",
        "egresos",
        "transacciones",
        "debitos",
        "creditos",
    ]
    display_scored = scored[[c for c in display_cols if c in scored.columns]]
    per_band_limit = 400
    sampled_pieces = []
    for band in ("Crítico", "Alto", "Medio", "Bajo"):
        band_rows = display_scored[display_scored["clasificacion"] == band].head(per_band_limit)
        sampled_pieces.append(band_rows)
    clientes = pd.concat(sampled_pieces).drop_duplicates(subset=["cliente_id"])
    clientes = clientes.sort_values("probabilidad_mora", ascending=False)
    payload = {"summary": summary, "clientes": clientes.replace({np.nan: None}).to_dict(orient="records")}
    with (output_dir / "dashboard.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera datos del dashboard de riesgo de mora.")
    parser.add_argument("--dataset", default="dataset_modelo_mora.csv")
    parser.add_argument("--model", default="../outputs/modelo_mora.joblib")
    parser.add_argument("--credit-dir", default="..")
    parser.add_argument("--output-dir", default="frontend/data")
    args = parser.parse_args()

    build_dashboard_payload(Path(args.dataset), Path(args.model), Path(args.credit_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
