# CoopTech Tulcán MVP · Mora ≥ 30 días

MVP web para el reto DevIAthon de Cooperativa Tulcán. Esta versión clasifica a los socios según la
probabilidad de tener (o entrar en) mora real (`dias_mora ≥ 30`), umbral usado por la industria
para considerar a un crédito en categoría C o peor. Prioriza el 10 % más riesgoso para acciones
preventivas de Crédito, Cobranza y Riesgos.

## Qué incluye

- Dashboard web estático en `frontend/`.
- Datos precalculados del modelo en `frontend/data/dashboard.json`.
- CSV completo para análisis o carga en Supabase: `frontend/data/clientes_riesgo.csv`.
- Script reproducible para regenerar riesgo: `scripts/generate_risk_data.py`.
- Script de entrenamiento: `train_mora_model.py` (default `--days-threshold 30`).
- Schema Supabase en `supabase/schema.sql`.

## Ejecutar el MVP

```powershell
cd frontend
python -m http.server 8000
```

Abrir:

```text
http://localhost:8000
```

## Reentrenar el modelo

Los archivos crudos (`DatsSabanaAhorro*.csv`, `Trns*.csv`, `DataSabanaCred*.xls`) deben estar en una
carpeta (ej. `..`). Luego:

```powershell
python train_mora_model.py --data-dir .. --output-dir outputs --days-threshold 30
```

## Regenerar datos del dashboard

```powershell
python scripts/generate_risk_data.py `
  --dataset outputs/dataset_modelo_mora.csv `
  --model outputs/modelo_mora.joblib `
  --credit-dir ..
```

El modelo calcula `probabilidad_mora` con validación cruzada (cada cliente se predice con un modelo
que no lo vio). El monto estimado en riesgo se obtiene multiplicando esa probabilidad por el saldo
pendiente del crédito (`saldo_por_vencer` o `saldo_capital`). También se conserva el `saldo_vencido`
para mostrar una alerta total.

## Reglas de clasificación

Cada socio recibe una banda combinando dos criterios. La banda final es la más débil de las dos.

| Banda    | Probabilidad de mora | Monto estimado en riesgo |
|----------|----------------------|--------------------------|
| Crítico  | ≥ 75 %               | ≥ USD 10.000             |
| Alto     | ≥ 50 %               | ≥ USD 3.000              |
| Medio    | ≥ 25 %               | ≥ USD 500                |
| Bajo     | < 25 %               | < USD 500                |

Ejemplo: probabilidad 90 % con exposición de USD 200 se clasifica como Bajo porque el monto es Bajo. Los umbrales están definidos en `scripts/generate_risk_data.py` (`PROBABILITY_BANDS` y `AMOUNT_BANDS`) y se pueden ajustar sin tocar el frontend.

## Supabase

1. Crear un proyecto Supabase.
2. Ejecutar `supabase/schema.sql` en el SQL Editor.
3. Importar `frontend/data/clientes_riesgo.csv` en la tabla `clientes_riesgo_mora`.

Para el MVP se usa JSON local para evitar errores de configuración en la demo. Supabase queda listo como persistencia del mismo dataset.
