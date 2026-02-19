from __future__ import annotations

import os
import math
import argparse
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Opcional: estilo visual si seaborn está disponible
try:
    import seaborn as sns  # type: ignore
    sns.set(style="whitegrid")
except Exception:
    sns = None

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# =========================
# Utilidades
# =========================

def asegurar_directorio(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def cargar_csv(ruta: str) -> pd.DataFrame:
    """
    Lector robusto: intenta varias codificaciones comunes.
    """
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta}")
    errores = []
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(ruta, encoding=enc)
        except Exception as e:
            errores.append(f"{enc}: {e}")
    raise RuntimeError("No se pudo leer el CSV con codificaciones comunes:\n" + "\n".join(errores))


def normalizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Intenta mapear nombres de columnas comunes a un esquema estándar:
    - 'stock'     (ticker/símbolo)
    - 'endDate'   (fecha del periodo fiscal)
    - 'cash'      (efectivo y equivalentes)
    Mantiene el resto tal cual.
    """
    col_map = {c.lower(): c for c in df.columns}  # mapa lowercase -> original

    def buscar_alias(posibles: list[str]) -> str | None:
        for p in posibles:
            if p in col_map:
                return col_map[p]
        return None

    alias_stock = [
        'stock', 'ticker', 'symbol', 'sym', 'company', 'company_symbol'
    ]
    alias_end = [
        'enddate', 'fiscal_date', 'fiscaldate', 'date', 'reportdate',
        'period_end', 'asofdate', 'periodenddate'
    ]
    alias_cash = [
        'cash', 'totalcash', 'total_cash',
        'cashandequivalents', 'cash_and_equivalents',
        'cashandcashequivalents', 'cash_and_cash_equivalents',
        'cashandshortterminvestments', 'cash_and_short_term_investments',
        'cashandequivalentsatcarryingvalue'
    ]

    c_stock = buscar_alias(alias_stock)
    c_end = buscar_alias(alias_end)
    c_cash = buscar_alias(alias_cash)

    rename_map: dict[str, str] = {}
    if c_stock and c_stock != 'stock':
        rename_map[c_stock] = 'stock'
    if c_end and c_end != 'endDate':
        rename_map[c_end] = 'endDate'
    if c_cash and c_cash != 'cash':
        rename_map[c_cash] = 'cash'

    df2 = df.rename(columns=rename_map).copy()
    return df2


def inferir_periodicidad(fecha_series: pd.Series) -> str:
    """Heurística simple para periodicidad."""
    try:
        s = pd.to_datetime(fecha_series.dropna()).sort_values().unique()
        if len(s) < 3:
            return "desconocida"
        diffs = pd.Series(s).diff().dropna().astype('timedelta64[D]')
        md = float(pd.Series(diffs).median()) if len(diffs) else np.nan
        if np.isnan(md):
            return "desconocida"
        if 60 <= md <= 120:
            return "trimestral (aprox)"
        if 300 <= md <= 400:
            return "anual (aprox)"
        return "mixta/otra"
    except Exception:
        return "desconocida"


def documentar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea un diccionario de datos con: nombre, tipo, descripción tentativa, unidad,
    periodicidad y observaciones. Usa heurísticas por nombre.
    """
    filas: list[dict] = []
    periodicidad_global = inferir_periodicidad(df['endDate']) if 'endDate' in df.columns else "desconocida"

    descripciones_base = {
        'stock': ("string", "Identificador bursátil de la empresa (ticker/símbolo).", None, None),
        'endDate': ("date", "Fecha de cierre del periodo fiscal (trimestre/año).", None, periodicidad_global),
        'cash': ("num", "Efectivo y equivalentes de efectivo al cierre del periodo.", "USD", periodicidad_global),
        'revenue': ("num", "Ingresos/ventas netas del periodo.", "USD", periodicidad_global),
        'gross_profit': ("num", "Beneficio bruto: ingresos - costo de ventas.", "USD", periodicidad_global),
        'operating_income': ("num", "Resultado operativo tras gastos operativos.", "USD", periodicidad_global),
        'net_income': ("num", "Beneficio neto después de impuestos.", "USD", periodicidad_global),
        'assets': ("num", "Activos totales (balance).", "USD", "acumulado a la fecha (balance)"),
        'liabilities': ("num", "Pasivos totales (balance).", "USD", "acumulado a la fecha (balance)"),
        'equity': ("num", "Patrimonio/capital contable.", "USD", "acumulado a la fecha (balance)"),
        'operating_cash_flow': ("num", "Flujo neto de efectivo de actividades operativas.", "USD", periodicidad_global),
        'investing_cash_flow': ("num", "Flujo de efectivo de inversión.", "USD", periodicidad_global),
        'financing_cash_flow': ("num", "Flujo de efectivo de financiación.", "USD", periodicidad_global),
    }

    for c in df.columns:
        lc = c.lower()
        if c in descripciones_base:
            tipo, desc, unidad, periodicidad = descripciones_base[c]
        elif lc in descripciones_base:
            tipo, desc, unidad, periodicidad = descripciones_base[lc]
        else:
            # Heurísticas por palabras clave
            if any(k in lc for k in ['revenue', 'sales', 'turnover']):
                tipo, desc, unidad, periodicidad = ("num", "Ingresos/ventas del periodo.", "USD", periodicidad_global)
            elif any(k in lc for k in ['income', 'profit', 'earnings']):
                tipo, desc, unidad, periodicidad = ("num", "Resultado/beneficio del periodo.", "USD", periodicidad_global)
            elif any(k in lc for k in ['asset']):
                tipo, desc, unidad, periodicidad = ("num", "Activos (balance).", "USD", "acumulado a la fecha (balance)")
            elif any(k in lc for k in ['liabilit', 'debt', 'payable']):
                tipo, desc, unidad, periodicidad = ("num", "Pasivos/deuda (balance).", "USD", "acumulado a la fecha (balance)")
            elif any(k in lc for k in ['equity', 'bookvalue']):
                tipo, desc, unidad, periodicidad = ("num", "Patrimonio/capital contable.", "USD", "acumulado a la fecha (balance)")
            elif 'cash' in lc:
                tipo, desc, unidad, periodicidad = ("num", "Efectivo/caja/equivalentes.", "USD", periodicidad_global)
            elif any(k in lc for k in ['margin', 'ratio', 'percent', 'pct']):
                tipo, desc, unidad, periodicidad = ("num", "Indicador/ratio/porcentaje.", "%", periodicidad_global)
            elif 'date' in lc:
                tipo, desc, unidad, periodicidad = ("date", "Fecha asociada al periodo o reporte.", None, periodicidad_global)
            elif any(k in lc for k in ['stock', 'ticker', 'symbol']):
                tipo, desc, unidad, periodicidad = ("string", "Identificador bursátil de la empresa.", None, None)
            else:
                dtype = str(df[c].dtype)
                tipo = "string" if "object" in dtype else ("date" if "datetime" in dtype else "num")
                desc = "Columna no documentada (revisar fuente/dominio)."
                unidad = None
                periodicidad = periodicidad_global

        filas.append({
            "columna": c,
            "tipo_dato": tipo,
            "descripcion": desc,
            "unidad": unidad,
            "periodicidad": periodicidad,
            "observaciones": ""
        })

    dicc = pd.DataFrame(filas)
    return dicc


def asegurar_basicas(df: pd.DataFrame) -> None:
    faltantes = [c for c in ['stock', 'endDate', 'cash'] if c not in df.columns]
    if faltantes:
        raise ValueError(
            f"Faltan columnas necesarias: {faltantes}. "
            "Verifica el CSV o ajusta la función de normalización de columnas."
        )


def limpiar_basicas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['endDate'] = pd.to_datetime(df['endDate'], errors='coerce')
    df = df.dropna(subset=['stock', 'endDate', 'cash'])
    df = df.sort_values(['stock', 'endDate']).reset_index(drop=True)
    return df


def crear_lags_por_grupo(
    df: pd.DataFrame, col_grupo: str = 'stock', objetivo: str = 'cash', lags: tuple[int, ...] = (1, 2)
) -> pd.DataFrame:
    """Crea columnas de rezagos (lag) por empresa: para anual, lag1 y lag2 son razonables."""
    df = df.copy()
    for L in lags:
        df[f'{objetivo}_lag{L}'] = df.groupby(col_grupo)[objetivo].shift(L)
    return df


def split_temporal_80_20(df: pd.DataFrame, col_grupo: str = 'stock') -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Split temporal (sin shuffle) 80/20 por empresa.
    Retorna: { stock: (df_train, df_test) }
    """
    resultado: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for s, g in df.groupby(col_grupo):
        n = len(g)
        if n < 5:
            # muy poco para dividir con sentido
            continue
        corte = int(n * 0.8)
        train = g.iloc[:corte].copy()
        test = g.iloc[corte:].copy()
        resultado[s] = (train, test)
    return resultado


def entrenar_modelos_lineales(
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    features: list[str],
    objetivo: str = 'cash'
) -> tuple[dict[str, LinearRegression], dict[str, dict]]:
    """
    Entrena un modelo lineal por empresa usando las 'features' indicadas.
    Devuelve:
      - modelos: dict stock -> modelo
      - resultados: dict stock -> dict con y_test, y_pred, X_test, métricas y df_pred (con fecha)
    """
    modelos: dict[str, LinearRegression] = {}
    resultados: dict[str, dict] = {}

    for s, (train, test) in splits.items():
        train_ = train.dropna(subset=features + [objetivo]).copy()
        test_ = test.dropna(subset=features + [objetivo]).copy()

        if len(train_) < 3 or len(test_) < 1:
            continue

        X_train = train_[features].values
        y_train = train_[objetivo].values
        X_test = test_[features].values
        y_test = test_[objetivo].values

        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        rmse = math.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        modelos[s] = model
        df_pred = test_[['endDate', objetivo]].copy()
        df_pred['y_pred'] = y_pred

        resultados[s] = {
            "y_test": y_test,
            "y_pred": y_pred,
            "X_test": X_test,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "df_pred": df_pred
        }

    return modelos, resultados


def graficar_cash_por_empresa(df_sel: pd.DataFrame, stocks: list[str], outdir: str) -> None:
    for s in stocks:
        g = df_sel[df_sel['stock'] == s].copy()
        if g.empty:
            print(f"[AVISO] Sin datos para {s}.")
            continue
        plt.figure(figsize=(9, 4))
        plt.plot(g['endDate'], g['cash'], marker='o', label='Cash (USD)')
        plt.title(f'Cash vs Fecha — {s}')
        plt.xlabel('Fecha (endDate)')
        plt.ylabel('Cash (USD)')
        plt.xticks(rotation=30)
        plt.legend()
        plt.tight_layout()
        outpath = os.path.join(outdir, f"cash_{s}.png")
        plt.savefig(outpath, bbox_inches='tight', dpi=140)
        plt.close()
        print(f"[OK] Gráfica guardada: {outpath}")


def graficar_real_vs_pred(resultados: dict[str, dict], stocks: list[str], outdir: str) -> None:
    for s in stocks:
        if s not in resultados:
            print(f"[AVISO] Sin resultados para {s} (falta de datos tras lags/split).")
            continue
        r = resultados[s]
        dfp = r['df_pred'].copy()

        plt.figure(figsize=(9, 4))
        plt.plot(dfp['endDate'], dfp['cash'], marker='o', label='Real', color='tab:blue')
        plt.plot(dfp['endDate'], dfp['y_pred'], marker='o', linestyle='--', label='Predicho', color='tab:orange')
        plt.title(f'Real vs Predicho — {s}')
        plt.xlabel('Fecha (endDate)')
        plt.ylabel('Cash (USD)')
        plt.xticks(rotation=30)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        outpath = os.path.join(outdir, f"real_vs_pred_{s}.png")
        plt.savefig(outpath, bbox_inches='tight', dpi=140)
        plt.close()
        print(f"[OK] Gráfica guardada: {outpath}")


# =========================
# Main
# =========================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exploración, modelado y evaluación de cash por empresa (datos ANUALES)"
    )
    # 👇 Por defecto busca el CSV en la misma carpeta del script:
    default_csv = os.path.join(os.path.dirname(__file__), "balanceSheetHistory_annually.csv")
    p.add_argument('--csv', type=str, required=False, default=default_csv,
                   help=f'Ruta al CSV de entrada (dataset financiero). Por defecto: {default_csv}')
    p.add_argument('--stocks', type=str, default=None,
                   help='Lista de tickers separada por comas. Ej.: AAPL,MSFT,AMZN')
    p.add_argument('--outdir', type=str, default='./outputs', help='Carpeta de salida para tablas/gráficas.')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ruta_csv = args.csv
    outdir = args.outdir
    asegurar_directorio(outdir)

    # Paso 1 — Reconocer el dataset
    print("\n=== PASO 1 — Reconocer el dataset ===")
    df_raw = cargar_csv(ruta_csv)
    df = normalizar_columnas(df_raw)
    print("Columnas detectadas:")
    print(list(df.columns))

    diccionario = documentar_columnas(df)
    dicc_path = os.path.join(outdir, 'diccionario_datos.csv')
    diccionario.to_csv(dicc_path, index=False)
    print(f"[OK] Diccionario de datos guardado en: {dicc_path}")

    # Paso 2 — Seleccionar columnas relevantes
    print("\n=== PASO 2 — Seleccionar columnas relevantes (stock, endDate, cash) ===")
    asegurar_basicas(df)
    df_basic = df[['stock', 'endDate', 'cash']].copy()
    df_basic = limpiar_basicas(df_basic)
    print("Vista rápida de df_basic:")
    print(df_basic.head())
    print("Tipos de dato:")
    print(df_basic.dtypes)

    # Paso 3 — Separar por empresas y elegir 3
    print("\n=== PASO 3 — Selección de empresas y creación de features (ANUAL) ===")
    conteos = df_basic.groupby('stock')['endDate'].count().sort_values(ascending=False)
    if args.stocks:
        stocks_top3 = [s.strip() for s in args.stocks.split(',') if s.strip()]
    else:
        stocks_top3 = list(conteos.head(3).index)

    print(f"Empresas seleccionadas: {stocks_top3}")

    df_sel = df_basic[df_basic['stock'].isin(stocks_top3)].copy()
    df_sel = df_sel.sort_values(['stock', 'endDate']).reset_index(drop=True)

    # Features de lags (anual) y calendario (solo año)
    df_sel = crear_lags_por_grupo(df_sel, col_grupo='stock', objetivo='cash', lags=(1, 2))
    df_sel['anio'] = df_sel['endDate'].dt.year

    print("Muestra con features:")
    print(df_sel.head(10))

    # Paso 4 — Gráficas tiempo vs dinero
    print("\n=== PASO 4 — Gráficas cash vs fecha por empresa ===")
    graficar_cash_por_empresa(df_sel, stocks_top3, outdir)

    # Paso 5 — División 80/20
    print("\n=== PASO 5 — División temporal 80/20 por empresa ===")
    splits = split_temporal_80_20(df_sel, col_grupo='stock')
    if not splits:
        print("[AVISO] No fue posible crear splits 80/20 (demasiado pocas filas por empresa).")
    else:
        for s, (tr, te) in splits.items():
            rtrain = f"{tr['endDate'].min().date()}→{tr['endDate'].max().date()}" if len(tr) else "-"
            rtest = f"{te['endDate'].min().date()}→{te['endDate'].max().date()}" if len(te) else "-"
            print(f"{s}: train={len(tr)} filas [{rtrain}] | test={len(te)} filas [{rtest}]")

    # Paso 6 — Entrenar modelos lineales
    print("\n=== PASO 6 — Entrenamiento de modelos de regresión lineal (ANUAL) ===")
    features = ['cash_lag1', 'cash_lag2', 'anio']
    modelos, resultados = entrenar_modelos_lineales(splits, features=features, objetivo='cash')

    if not modelos:
        print("[AVISO] No se entrenaron modelos (verifique número de registros y lags disponibles).")
    else:
        print("Modelos entrenados:", list(modelos.keys()))
        for s, r in resultados.items():
            print(f"{s}: MSE={r['mse']:.2f}  RMSE={r['rmse']:.2f}  R2={r['r2']:.4f}")

    # Paso 7 — Gráficas Real vs Predicho
    print("\n=== PASO 7 — Gráficas Real vs Predicho ===")
    graficar_real_vs_pred(resultados, stocks_top3, outdir)

    # Paso 8 — Métricas y conclusión breve
    print("\n=== PASO 8 — Métricas (MSE, RMSE, R²) y resumen ===")
    filas = []
    for s in stocks_top3:
        if s in resultados:
            r = resultados[s]
            filas.append({"ticker": s, "MSE": r['mse'], "RMSE": r['rmse'], "R2": r['r2']})
        else:
            filas.append({"ticker": s, "MSE": np.nan, "RMSE": np.nan, "R2": np.nan})

    tabla_metricas = pd.DataFrame(filas).set_index('ticker')
    metricas_path = os.path.join(outdir, 'metricas_por_empresa.csv')
    tabla_metricas.to_csv(metricas_path)
    print("Métricas por empresa:\n", tabla_metricas)
    print(f"[OK] Tabla de métricas guardada en: {metricas_path}")

    # Conclusión rápida en consola
    for s, row in tabla_metricas.iterrows():
        r2 = row['R2']
        if pd.isna(r2):
            comentario = 'Sin evaluación (datos insuficientes tras lags/split).'
        else:
            comentario = 'Buen ajuste' if r2 >= 0.6 else 'Ajuste limitado/mejorable'
        rmse_txt = f"{row['RMSE']:.2f}" if not pd.isna(row['RMSE']) else 'NA'
        print(f"[{s}] RMSE={rmse_txt} | R2={r2:.4f} → {comentario}")

    print("\nListo. Revisa la carpeta de salida para gráficas y tablas.")


if __name__ == '__main__':
    main()