
"""
PANDAS REFERENCE - MACHINE LEARNING
===================================

Guía de consulta rápida para análisis y preparación de datos.

Proyecto de referencia:
E-commerce Shipping Time Prediction

Objetivo:
Aprender y consultar las operaciones más utilizadas de Pandas
en proyectos de Data Science y Machine Learning.

IMPORTANTE:
- Este archivo es principalmente una referencia.
- Cada sección contiene ejemplos independientes.
- No ejecutes todos los ejemplos sin revisar qué hacen.
- Conserva siempre el CSV original.
"""

# ============================================================
# 0. IMPORTACIONES Y CONFIGURACIÓN
# ============================================================

import pandas as pd
import numpy as np

from pathlib import Path


# Rutas del proyecto
RAW_PATH = Path("data/raw/shipping.csv")
PROCESSED_PATH = Path("data/processed/shipping_clean.csv")


# Columnas importantes de nuestro proyecto
TARGET = "shipping_hours"

DATE_COLUMNS = [
    "order_creation_date",
    "shipping_creation_date",
    "shipped_date",
    "delivered_date"
]

ID_COLUMNS = [
    "customer_id",
    "address_id",
    "shipping_id",
    "order_id"
]

NUMERIC_FEATURES = [
    "total_amount",
    "shipping_fee",
    "orders_last_7_days",
    "orders_last_30_days"
]

CATEGORICAL_FEATURES = [
    "carrier",
    "zip_code"
]


# ============================================================
# 1. CARGAR Y GUARDAR DATOS
# ============================================================

def load_data(path=RAW_PATH):
    """
    Lee un archivo CSV y devuelve un DataFrame.

    pd.read_csv():
        Lee archivos CSV.

    Parámetros útiles:
        filepath: ubicación del archivo.
        sep: separador de columnas.
        encoding: codificación de caracteres.
        parse_dates: columnas que contienen fechas.
        dtype: permite especificar tipos de datos.

    Ejemplo:
        df = pd.read_csv("data/raw/shipping.csv")

    IMPORTANTE:
        No fuerces parse_dates si no has comprobado
        que los nombres de las columnas existen.
    """

    return pd.read_csv(path)


def save_data(df, path=PROCESSED_PATH):
    """
    Guarda un DataFrame en formato CSV.

    index=False:
        Evita guardar el índice de Pandas como columna.

    Ejemplo:
        df.to_csv("data/processed/shipping_clean.csv",
                  index=False)
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(path, index=False)


# ============================================================
# 2. INSPECCIONAR LOS DATOS
# ============================================================

def inspect_data(df):
    """
    Muestra información general del DataFrame.
    """

    print("\n========== DIMENSIONES ==========")

    # Número de filas y columnas
    print("Shape:", df.shape)

    # Número de filas
    print("Filas:", df.shape[0])

    # Número de columnas
    print("Columnas:", df.shape[1])

    print("\n========== PRIMERAS FILAS ==========")

    # Muestra las primeras 5 filas
    print(df.head())

    print("\n========== COLUMNAS ==========")

    # Nombres de las columnas
    print(df.columns.tolist())

    print("\n========== TIPOS DE DATOS ==========")

    # Tipo de cada columna
    print(df.dtypes)

    print("\n========== INFORMACIÓN GENERAL ==========")

    # Valores no nulos, tipos y memoria
    df.info()

    print("\n========== ESTADÍSTICAS ==========")

    # Estadísticas de columnas numéricas
    print(df.describe())

    print("\n========== ESTADÍSTICAS COMPLETAS ==========")

    # Incluye columnas categóricas
    print(df.describe(include="all"))


# ============================================================
# 3. SERIES Y DATAFRAMES
# ============================================================

def selection_examples(df):
    """
    Ejemplos de selección de columnas y filas.
    """

    # Una columna: devuelve una Series
    carrier = df["carrier"]

    # Varias columnas: devuelve un DataFrame
    subset = df[["carrier", "shipping_hours"]]

    # Primera fila
    first_row = df.iloc[0]

    # Primeras cinco filas
    first_five = df.iloc[0:5]

    # Primeras cinco filas y tres columnas
    small_table = df.iloc[0:5, 0:3]

    # Seleccionar mediante etiquetas
    # Busca la fila cuyo índice sea 0
    if 0 in df.index:
        first_carrier = df.loc[0, "carrier"]

    # Seleccionar todas las filas y dos columnas
    selected = df.loc[:, ["carrier", "shipping_hours"]]

    return subset


# ============================================================
# 4. FILTRAR DATOS
# ============================================================

def filtering_examples(df):
    """
    Ejemplos de filtros booleanos.

    Operadores:
        ==  Igual
        !=  Diferente
        >   Mayor
        <   Menor
        >=  Mayor o igual
        <=  Menor o igual

        &   AND (Y)
        |   OR (O)
        ~   NOT (Negación)

    IMPORTANTE:
        Utiliza paréntesis en cada condición.
        Usa & y | en lugar de and y or.
    """

    # Envíos que tardaron más de 48 horas
    slow_shipments = df[df["shipping_hours"] > 48]

    # Envíos realizados por DHL
    dhl_shipments = df[df["carrier"] == "DHL"]

    # DHL con más de 48 horas
    condition = (
        (df["carrier"] == "DHL") &
        (df["shipping_hours"] > 48)
    )

    filtered = df[condition]

    # Envíos realizados por DHL o UPS
    selected_carriers = df[
        df["carrier"].isin(["DHL", "UPS"])
    ]

    # Envíos que NO fueron realizados por DHL o UPS
    other_carriers = df[
        ~df["carrier"].isin(["DHL", "UPS"])
    ]

    # Tiempos entre 24 y 96 horas, incluidos los límites
    normal_range = df[
        df["shipping_hours"].between(24, 96)
    ]

    # Filas donde falta el tiempo de envío
    missing_target = df[
        df["shipping_hours"].isna()
    ]

    return filtered


# ============================================================
# 5. VALORES FALTANTES
# ============================================================

def missing_values_report(df):
    """
    Analiza los valores faltantes.

    isna():
        Devuelve True donde falta un valor.

    sum():
        Cuenta los valores True.

    mean():
        Calcula la proporción de valores faltantes.
    """

    # Cantidad de nulos por columna
    missing_count = df.isna().sum()

    # Porcentaje de nulos por columna
    missing_percentage = df.isna().mean() * 100

    report = pd.DataFrame({
        "missing_count": missing_count,
        "missing_percentage": missing_percentage
    })

    return report.sort_values(
        "missing_percentage",
        ascending=False
    )


def missing_values_examples(df):
    """
    Ejemplos de tratamiento de valores faltantes.
    """

    # Eliminar filas donde falta el target
    df_without_missing_target = df.dropna(
        subset=["shipping_hours"]
    ).copy()

    # Sustituir faltantes por cero
    # SOLO cuando cero tenga sentido para esa variable.
    df["shipping_fee"] = df["shipping_fee"].fillna(0)

    # Sustituir faltantes por la mediana
    median_fee = df["shipping_fee"].median()

    df["shipping_fee"] = df["shipping_fee"].fillna(
        median_fee
    )

    return df_without_missing_target


# ============================================================
# 6. DUPLICADOS
# ============================================================

def duplicates_report(df):
    """
    Detecta filas duplicadas.
    """

    # True para las filas duplicadas
    duplicated_rows = df.duplicated()

    # Cantidad de filas duplicadas
    duplicated_count = duplicated_rows.sum()

    print("Duplicados:", duplicated_count)

    # Mostrar filas duplicadas
    print(df[duplicated_rows])

    # Comprobar duplicados según una columna
    # Por ejemplo, order_id
    if "order_id" in df.columns:
        print(
            "Pedidos repetidos:",
            df.duplicated(subset=["order_id"]).sum()
        )


def remove_duplicates(df):
    """
    Elimina filas completamente duplicadas.

    CUIDADO:
        No elimines filas solo porque compartan order_id.
        Un pedido podría tener más de un envío.
        Primero comprueba cuál es la unidad de observación.
    """

    return df.drop_duplicates().copy()


# ============================================================
# 7. TIPOS DE DATOS
# ============================================================

def fix_data_types(df):
    """
    Corrige tipos de datos.

    astype():
        Convierte una columna a otro tipo.

    to_datetime():
        Convierte valores a fechas.

    zip_code debe ser texto porque identifica una zona,
    no representa una cantidad matemática.
    """

    df = df.copy()

    # Código postal como texto
    if "zip_code" in df.columns:
        df["zip_code"] = df["zip_code"].astype("string")

    # Transportista como categoría
    if "carrier" in df.columns:
        df["carrier"] = df["carrier"].astype("category")

    # Convertir fechas
    for column in DATE_COLUMNS:

        if column in df.columns:

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

    return df


# ============================================================
# 8. TRABAJAR CON FECHAS
# ============================================================

def date_examples(df):
    """
    Operaciones habituales con fechas.

    .dt:
        Permite acceder a componentes de una fecha.

    year: año
    month: mes
    day: día
    hour: hora
    dayofweek: día de la semana (lunes = 0)
    """

    df = df.copy()

    df["order_creation_date"] = pd.to_datetime(
        df["order_creation_date"],
        errors="coerce"
    )

    # Extraer año
    df["order_year"] = (
        df["order_creation_date"].dt.year
    )

    # Extraer mes
    df["order_month"] = (
        df["order_creation_date"].dt.month
    )

    # Extraer día
    df["order_day"] = (
        df["order_creation_date"].dt.day
    )

    # Extraer hora
    df["order_hour"] = (
        df["order_creation_date"].dt.hour
    )

    # Día de la semana: lunes = 0, domingo = 6
    df["order_day_of_week"] = (
        df["order_creation_date"].dt.dayofweek
    )

    # Calcular duración entre fechas
    # Resultado: timedelta
    duration = (
        df["delivered_date"] - df["shipped_date"]
    )

    # Convertir duración a horas
    df["shipping_hours"] = (
        duration.dt.total_seconds() / 3600
    )

    # Ordenar cronológicamente
    df = df.sort_values("order_creation_date")

    return df


# ============================================================
# 9. CREAR Y MODIFICAR COLUMNAS
# ============================================================

def feature_creation_examples(df):
    """
    Ejemplos de Feature Engineering.

    Feature Engineering:
        Crear nuevas variables a partir de los datos
        existentes para intentar mejorar un modelo.
    """

    df = df.copy()

    # Copiar una columna
    df["shipping_cost_copy"] = df["shipping_fee"]

    # Sumar columnas
    df["total_cost"] = (
        df["total_amount"] + df["shipping_fee"]
    )

    # Multiplicar una columna
    df["shipping_fee_double"] = (
        df["shipping_fee"] * 2
    )

    # Transformación logarítmica
    # log1p(x) = ln(1 + x)
    # Útil para variables no negativas y asimétricas.
    df["shipping_fee_log"] = np.log1p(
        df["shipping_fee"]
    )

    # Crear variable booleana
    df["slow_shipping"] = (
        df["shipping_hours"] > 48
    )

    # Crear columna según una condición
    df["shipping_category"] = np.where(
        df["shipping_hours"] > 48,
        "Slow",
        "Fast"
    )

    # Modificar valores usando loc
    df.loc[
        df["shipping_hours"] > 72,
        "shipping_category"
    ] = "Very Slow"

    # Renombrar columnas
    df = df.rename(columns={
        "carrier": "shipping_carrier"
    })

    # Eliminar columnas
    # df = df.drop(columns=["carrier_id"])

    return df


# ============================================================
# 10. AGRUPAR DATOS: GROUPBY
# ============================================================

def groupby_examples(df):
    """
    groupby():
        Divide los datos en grupos.

    agg():
        Calcula estadísticas para cada grupo.

    Útil para comparar transportistas, meses,
    códigos postales y otras categorías.
    """

    # Tiempo promedio por transportista
    average_by_carrier = (
        df.groupby("carrier", observed=True)
        ["shipping_hours"]
        .mean()
    )

    # Varias estadísticas por transportista
    statistics_by_carrier = (
        df.groupby("carrier", observed=True)
        ["shipping_hours"]
        .agg([
            "count",
            "mean",
            "median",
            "min",
            "max",
            "std"
        ])
    )

    # Agrupar por transportista y mes
    if "order_month" in df.columns:

        carrier_by_month = (
            df.groupby(
                ["carrier", "order_month"],
                observed=True
            )["shipping_hours"]
            .mean()
        )

    # Número de filas por grupo
    rows_per_carrier = (
        df.groupby("carrier", observed=True)
        .size()
    )

    # Contar valores no nulos de una columna
    non_null_per_carrier = (
        df.groupby("carrier", observed=True)
        ["shipping_hours"]
        .count()
    )

    return statistics_by_carrier


# ============================================================
# 11. FRECUENCIAS Y VALORES ÚNICOS
# ============================================================

def categorical_analysis(df):
    """
    Funciones para analizar variables categóricas.
    """

    # Valores diferentes
    print(df["carrier"].unique())

    # Número de valores diferentes
    print(df["carrier"].nunique())

    # Frecuencia de cada categoría
    print(df["carrier"].value_counts())

    # Frecuencia en porcentajes
    print(
        df["carrier"].value_counts(normalize=True) * 100
    )


# ============================================================
# 12. ORDENAR DATOS
# ============================================================

def sorting_examples(df):
    """
    sort_values():
        Ordena filas según los valores de una columna.
    """

    # Menor a mayor
    ascending = df.sort_values("shipping_hours")

    # Mayor a menor
    descending = df.sort_values(
        "shipping_hours",
        ascending=False
    )

    # Ordenar por varias columnas
    multiple_columns = df.sort_values(
        ["carrier", "shipping_hours"],
        ascending=[True, False]
    )

    return descending


# ============================================================
# 13. COMBINAR DATAFRAMES
# ============================================================

def merge_examples(orders_df, shipping_df):
    """
    merge():
        Combina DataFrames mediante columnas relacionadas.
        Es equivalente a los JOIN de SQL.

    how:
        inner = coincidencias
        left  = todas las filas de la izquierda
        right = todas las filas de la derecha
        outer = todas las filas de ambos lados

    validate:
        Comprueba la cardinalidad esperada de la relación.
    """

    result = pd.merge(
        orders_df,
        shipping_df,
        on="order_id",
        how="inner",
        validate="one_to_one"
    )

    return result


def concat_examples(df1, df2):
    """
    concat():
        Une DataFrames.

    axis=0:
        Une filas (verticalmente).

    axis=1:
        Une columnas (horizontalmente).
    """

    combined = pd.concat(
        [df1, df2],
        axis=0,
        ignore_index=True
    )

    return combined


# ============================================================
# 14. TABLAS DINÁMICAS
# ============================================================

def pivot_table_example(df):
    """
    pivot_table():
        Resume datos en forma de tabla dinámica.

    values:
        Columna cuyos valores queremos analizar.

    index:
        Variable que aparecerá en las filas.

    columns:
        Variable que aparecerá en las columnas.

    aggfunc:
        Operación estadística que se aplicará.
    """

    table = pd.pivot_table(
        df,
        values="shipping_hours",
        index="carrier",
        columns="order_month",
        aggfunc="mean",
        observed=True
    )

    return table


# ============================================================
# 15. ESTADÍSTICA Y CORRELACIÓN
# ============================================================

def statistics_examples(df):
    """
    Operaciones estadísticas habituales.
    """

    column = df["shipping_hours"]

    # Media
    print("Media:", column.mean())

    # Mediana
    print("Mediana:", column.median())

    # Desviación estándar
    print("Desviación:", column.std())

    # Mínimo
    print("Mínimo:", column.min())

    # Máximo
    print("Máximo:", column.max())

    # Cuartiles
    print("Q1:", column.quantile(0.25))
    print("Q2:", column.quantile(0.50))
    print("Q3:", column.quantile(0.75))

    # Correlación de Pearson entre variables numéricas
    print(df.corr(numeric_only=True))

    # Correlación de una variable con otra
    print(
        df["shipping_fee"].corr(
            df["shipping_hours"]
        )
    )

    # Correlación de Spearman
    print(
        df.corr(
            method="spearman",
            numeric_only=True
        )
    )


# ============================================================
# 16. DETECTAR OUTLIERS: MÉTODO IQR
# ============================================================

def detect_outliers(df, column):
    """
    Detecta posibles valores extremos mediante IQR.

    IQR = Q3 - Q1

    Límite inferior = Q1 - 1.5 * IQR
    Límite superior = Q3 + 1.5 * IQR

    IMPORTANTE:
        Un outlier no es necesariamente un error.
        Investiga el registro antes de eliminarlo.
    """

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    return outliers


# ============================================================
# 17. PREPARAR X E Y PARA MACHINE LEARNING
# ============================================================

def prepare_xy(df, features, target=TARGET):
    """
    Separa variables predictoras y variable objetivo.

    X:
        Variables que el modelo utiliza para predecir.

    y:
        Variable que queremos predecir.

    IMPORTANTE:
        No incluyas identificadores como features sin
        una justificación.

        No uses total_delivery_hours para predecir
        shipping_hours: contiene información relacionada
        directamente con el objetivo.

        No uses shipped_date ni delivered_date si el
        modelo debe predecir desde la creación del pedido.
    """

    X = df[features].copy()
    y = df[target].copy()

    return X, y


# ============================================================
# 18. ONE-HOT ENCODING
# ============================================================

def one_hot_encoding_example(df):
    """
    pd.get_dummies():

        Convierte categorías en columnas binarias.

    Ejemplo:
        carrier = DHL, UPS, FedEx

        Se convierte en:
        carrier_DHL
        carrier_UPS
        carrier_FedEx

    IMPORTANTE:
        Para proyectos reales conviene utilizar
        OneHotEncoder de Scikit-learn dentro de un Pipeline.

        Así evitamos inconsistencias entre entrenamiento
        y prueba y podemos controlar categorías desconocidas.
    """

    encoded = pd.get_dummies(
        df,
        columns=["carrier"],
        dtype=int
    )

    return encoded


# ============================================================
# 19. CONVERTIR A NUMPY
# ============================================================

def numpy_conversion_examples(X, y):
    """
    Convierte DataFrames y Series a arrays de NumPy.

    to_numpy():
        Devuelve los datos como un array.

    Útil para implementar algoritmos matemáticos
    manualmente o trabajar con bibliotecas compatibles.
    """

    X_array = X.to_numpy()
    y_array = y.to_numpy()

    print("Forma de X:", X_array.shape)
    print("Forma de y:", y_array.shape)

    return X_array, y_array


# ============================================================
# 20. DIVISIÓN CRONOLÓGICA 80/20
# ============================================================

def chronological_split(df, date_column="order_creation_date"):
    """
    Divide los datos cronológicamente.

    Primer 80%:
        Entrenamiento.

    Último 20%:
        Prueba.

    Es útil para datos temporales porque evita entrenar
    con registros futuros y evaluar con registros pasados.

    No calcula transformaciones estadísticas:
    esas deben ajustarse únicamente con entrenamiento.
    """

    df = df.sort_values(date_column).copy()

    split_index = int(len(df) * 0.8)

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    return train_df, test_df


# ============================================================
# 21. ERRORES Y BUENAS PRÁCTICAS
# ============================================================

"""
1. No sobrescribas el CSV original.

2. No elimines valores faltantes sin investigar.

3. No elimines duplicados sin comprender qué representa
   cada fila.

4. Utiliza .copy() cuando crees DataFrames independientes
   que después vas a modificar.

5. Para combinar condiciones utiliza & y |,
   no and y or.

6. Usa loc para seleccionar mediante etiquetas
   e iloc para seleccionar mediante posiciones.

7. Prefiere operaciones vectorizadas antes que apply()
   cuando sea posible.

8. No utilices identificadores como features sin una
   justificación.

9. Evita Data Leakage: no utilices información que no
   estaría disponible en el momento de la predicción.

10. Calcula medias, medianas, escalados y otras
    transformaciones aprendidas usando solo entrenamiento.

11. No conviertas categorías en números ordinales
    arbitrariamente.

12. No confundas correlación con causalidad.

13. Un outlier no debe eliminarse automáticamente.

14. Comprueba siempre las dimensiones después de filtrar,
    combinar o eliminar registros.
"""


# ============================================================
# 22. EJECUCIÓN DE EJEMPLO
# ============================================================

def main():
    """
    Ejemplo de inicio de un análisis con Pandas.

    Puedes ejecutar este archivo para cargar el CSV
    y obtener un primer informe.
    """

    print("Cargando dataset...")

    df = load_data()

    print("\nDataset cargado correctamente.")

    # Inspección inicial
    inspect_data(df)

    # Informe de valores faltantes
    print("\n========== VALORES FALTANTES ==========")
    print(missing_values_report(df))

    # Duplicados
    print("\n========== DUPLICADOS ==========")
    print("Total:", df.duplicated().sum())

    # Frecuencia de transportistas
    if "carrier" in df.columns:
        print("\n========== TRANSPORTISTAS ==========")
        print(df["carrier"].value_counts())

    print("\nAnálisis inicial terminado.")


# Ejecutar main solamente cuando se ejecute este archivo
# directamente, no cuando se importe desde otro archivo.

if __name__ == "__main__":
    main()
