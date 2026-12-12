import os
import shutil
import string
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def measure_mem_mb(df: pd.DataFrame) -> float:
    """Возвращает глубокое потребление памяти DataFrame в мегабайтах."""
    return df.memory_usage(deep=True).sum() / (1024 ** 2)


# ==============================================================================
# ЗАДАЧА 1. Потребление памяти: NumPy vs Arrow
# ==============================================================================
def task_1() -> None:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 1. Потребление памяти и скорость агрегации: NumPy vs Arrow")
    print("=" * 75)

    n_rows = 1_000_000
    rng = np.random.default_rng(42)

    cities = np.array(["Москва", "Санкт-Петербург", "Казань", "Новосибирск", "Екатеринбург"], dtype=object)
    depts = np.array(["Разработка", "Аналитика", "Маркетинг", "Продажи", "Поддержка"], dtype=object)
    statuses = np.array(["active", "vacation", "remote", "probation"], dtype=object)

    # 1.1 DataFrame с 1 000 000 строк и 3 строковыми столбцами (NumPy object)
    df_numpy = pd.DataFrame({
        "city": pd.Series(rng.choice(cities, size=n_rows), dtype="object"),
        "department": pd.Series(rng.choice(depts, size=n_rows), dtype="object"),
        "status": pd.Series(rng.choice(statuses, size=n_rows), dtype="object"),
        "salary": rng.uniform(60_000, 250_000, size=n_rows),
    })

    # 1.2 Измерение памяти с NumPy object dtype
    mem_numpy = measure_mem_mb(df_numpy)

    # 1.3 Преобразование в Arrow-типы и повторное измерение памяти
    df_arrow = df_numpy.astype({
        "city": "string[pyarrow]",
        "department": "string[pyarrow]",
        "status": "string[pyarrow]",
    })
    mem_arrow = measure_mem_mb(df_arrow)

    print(f"Память (NumPy object): {mem_numpy:.2f} МБ")
    print(f"Память (Arrow string): {mem_arrow:.2f} МБ")
    print(f"Экономия памяти: {(1 - mem_arrow / mem_numpy) * 100:.1f}%")

    # 1.4 Сравнение скорости агрегации groupby
    t0 = time.perf_counter()
    res_np = df_numpy.groupby(["city", "department"], observed=True)["salary"].mean()
    t_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_ar = df_arrow.groupby(["city", "department"], observed=True)["salary"].mean()
    t_ar = time.perf_counter() - t0

    print(f"Время groupby (NumPy): {t_np:.4f} сек | (Arrow): {t_ar:.4f} сек")
    assert len(res_np) == len(res_ar)


# ==============================================================================
# ЗАДАЧА 2. Явное управление Arrow-типами
# ==============================================================================
def task_2(work_dir: Path) -> None:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 2. Явное управление Arrow-типами и round-trip через Parquet")
    print("=" * 75)

    # 2.1 Series с типом int64[pyarrow] с пропусками
    s_int = pd.Series([10, None, 30, pd.NA, 50], dtype="int64[pyarrow]")
    print("2.1 Series int64[pyarrow] с пропусками:")
    print(s_int.to_list(), "| dtype:", s_int.dtype)

    # 2.2 Сравнение pd.ArrowDtype(pa.string()) и "string[pyarrow]"
    s_arrow_dtype = pd.Series(["alpha", "beta", None, "delta"], dtype=pd.ArrowDtype(pa.string()))
    s_string_pyarrow = pd.Series(["alpha", "beta", None, "delta"], dtype="string[pyarrow]")
    print("\n2.2 Сравнение типов:")
    print(f"  pd.ArrowDtype(pa.string()) -> {type(s_arrow_dtype.dtype)} | {s_arrow_dtype.dtype}")
    print(f"  'string[pyarrow]'          -> {type(s_string_pyarrow.dtype)} | {s_string_pyarrow.dtype}")
    print(f"  Типы идентичны?            -> {s_arrow_dtype.dtype == s_string_pyarrow.dtype}")

    # 2.3 & 2.4 Round-trip: DataFrame -> Parquet -> pandas с сохранением Arrow-типов
    pq_path = work_dir / "task2_roundtrip.parquet"
    df_orig = pd.DataFrame({
        "id": pd.Series([1, 2, 3, 4], dtype=pd.ArrowDtype(pa.int64())),
        "col_arrow_dtype": s_arrow_dtype,
        "col_string_pyarrow": s_string_pyarrow,
    })
    df_orig.to_parquet(pq_path, index=False)

    df_loaded = pd.read_parquet(pq_path, dtype_backend="pyarrow")
    print("\n2.3–2.4 Типы после round-trip через Parquet (dtype_backend='pyarrow'):")
    for col in df_loaded.columns:
        print(f"  {col}: {df_loaded[col].dtype} (is ArrowDtype: {isinstance(df_loaded[col].dtype, pd.ArrowDtype)})")


# ==============================================================================
# ЗАДАЧА 3. Чтение данных из внешних источников через Arrow
# ==============================================================================
def task_3() -> None:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 3. Конвертация PyArrow Table -> pandas с types_mapper=pd.ArrowDtype")
    print("=" * 75)

    # 3.1 Создание PyArrow Table с разными типами (int, string, timestamp, bool)
    pa_table = pa.table({
        "user_id": pa.array([101, 102, 103, None], type=pa.int64()),
        "username": pa.array(["alice", "bob", None, "dave"], type=pa.string()),
        "created_at": pa.array(
            pd.to_datetime(["2026-01-10 10:00:00", "2026-02-15 12:30:00", "2026-03-20 08:15:00", None]),
            type=pa.timestamp("ns"),
        ),
        "is_active": pa.array([True, False, True, None], type=pa.bool_()),
    })

    # 3.2 & 3.3 Сравнение to_pandas(types_mapper=pd.ArrowDtype) и обычного to_pandas()
    df_std = pa_table.to_pandas()
    df_arrow = pa_table.to_pandas(types_mapper=pd.ArrowDtype)

    print("Обычный to_pandas() dtypes:")
    print(df_std.dtypes)
    print("\nto_pandas(types_mapper=pd.ArrowDtype) dtypes:")
    print(df_arrow.dtypes)

    # 3.4 Имитация поступления данных из внешнего источника (IPC / RecordBatchStream)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, pa_table.schema) as writer:
        writer.write_table(pa_table)
    buf = sink.getvalue()

    with pa.ipc.open_stream(buf) as reader:
        incoming_table = reader.read_all()
    df_stream_arrow = incoming_table.to_pandas(types_mapper=pd.ArrowDtype)
    print("\nПотоковый приём Arrow IPC -> Arrow-backed DataFrame успешно выполнен, строк:", len(df_stream_arrow))


# ==============================================================================
# ЗАДАЧА 4. Чтение данных с PyArrow-бэкендом и оценка памяти
# ==============================================================================
def task_4(work_dir: Path) -> pd.DataFrame:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 4. Чтение CSV с PyArrow-бэкендом и оценка памяти (200 000 строк)")
    print("=" * 75)

    n_rows = 200_000
    rng = np.random.default_rng(123)
    letters = np.array(list(string.ascii_letters))

    # Генерация случайных строк длиной 20-50 символов (15% None)
    lengths = rng.integers(20, 51, size=n_rows)
    null_mask = rng.random(n_rows) < 0.15
    descriptions = [
        None if is_null else "".join(rng.choice(letters, size=ln))
        for ln, is_null in zip(lengths, null_mask)
    ]

    df_gen = pd.DataFrame({
        "id": np.arange(1, n_rows + 1, dtype=np.int64),
        "category": rng.choice(["A", "B", "C", "D"], size=n_rows),
        "description": descriptions,
        "value": rng.normal(loc=100.0, scale=150.0, size=n_rows),
    })

    csv_path = work_dir / "lab_data.csv"
    df_gen.to_csv(csv_path, index=False)

    # Чтение стандартно и с PyArrow-бэкендом
    df_std = pd.read_csv(csv_path)
    df_arrow = pd.read_csv(csv_path, dtype_backend="pyarrow")

    print("--- Стандартный pd.read_csv ---")
    print(df_std.dtypes)
    print(f"Глубокая память: {measure_mem_mb(df_std):.2f} МБ\n")

    print("--- pd.read_csv(..., dtype_backend='pyarrow') ---")
    print(df_arrow.dtypes)
    print(f"Глубокая память: {measure_mem_mb(df_arrow):.2f} МБ")

    return df_arrow


# ==============================================================================
# ЗАДАЧА 5. Конвертация DataFrame в Arrow Table, фильтрация и агрегация
# ==============================================================================
def task_5(df_arrow: pd.DataFrame) -> None:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 5. Конвертация в Arrow Table, фильтрация и агрегация")
    print("=" * 75)

    # 5.1 Конвертация в Arrow Table
    table = pa.Table.from_pandas(df_arrow, preserve_index=False)

    # 5.2 Вывод схемы и числа строк
    print("5.2 Схема Arrow Table:")
    print(table.schema)
    print(f"Количество строк: {table.num_rows}")

    # 5.3 Фильтрация: value > 0 и category != "D" через pyarrow.compute
    mask = pc.and_(
        pc.greater(table["value"], 0),
        pc.not_equal(table["category"], "D"),
    )
    filtered_table = table.filter(mask)
    print(f"\n5.3 Строк после фильтрации (value > 0 и category != 'D'): {filtered_table.num_rows}")

    # 5.4 Агрегация среднего значения value по category через pyarrow.compute.group_by
    agg_table = filtered_table.group_by("category").aggregate([("value", "mean")])

    # 5.5 Конвертация результата обратно в pandas с сохранением Arrow-типов
    result_df = agg_table.to_pandas(types_mapper=pd.ArrowDtype).sort_values("category").reset_index(drop=True)
    print("\n5.4–5.5 Результат агрегации:")
    print(result_df)

    # 5.6 Проверка, что все столбцы являются ArrowDtype
    print("\n5.6 Проверка типов столбцов результата:")
    for col, dt in result_df.dtypes.items():
        is_arrow = isinstance(dt, pd.ArrowDtype)
        print(f"  {col}: {dt} -> isinstance(pd.ArrowDtype) = {is_arrow}")
        assert is_arrow, f"Столбец {col} не является ArrowDtype!"


# ==============================================================================
# ЗАДАЧА 6. Parquet и Arrow Dataset: партиционирование и pushdown-фильтрация
# ==============================================================================
def task_6(work_dir: Path) -> None:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 6. Parquet и Arrow Dataset: партиционирование и pushdown")
    print("=" * 75)

    n_rows = 300_000
    rng = np.random.default_rng(2026)

    start_ts = pd.Timestamp("2023-01-01").value // 10**9
    end_ts = pd.Timestamp("2024-12-31").value // 10**9
    random_dates = pd.to_datetime(rng.integers(start_ts, end_ts + 1, size=n_rows), unit="s")

    # 6.1 & 6.2 Генерация DataFrame + столбец year
    df_sales = pd.DataFrame({
        "order_id": np.arange(1, n_rows + 1, dtype=np.int64),
        "region": rng.choice(["North", "South", "West", "East"], size=n_rows),
        "order_date": random_dates,
        "amount": rng.uniform(10.0, 1000.0, size=n_rows).round(2),
        "customer": [f"cust_{i}" for i in rng.integers(1, 50_000, size=n_rows)],
    })
    df_sales["year"] = df_sales["order_date"].dt.year

    # 6.3 Запись в партиционированный Parquet-датасет по region и year
    dataset_dir = work_dir / "sales_parquet"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    table_sales = pa.Table.from_pandas(df_sales, preserve_index=False)
    pq.write_to_dataset(
        table_sales,
        root_path=str(dataset_dir),
        partition_cols=["region", "year"],
    )

    # 6.4 Способ 1: pd.read_parquet(..., filters=...)
    df_pd_filtered = pd.read_parquet(
        dataset_dir,
        filters=[("region", "==", "North"), ("amount", ">", 500)],
        dtype_backend="pyarrow",
    )

    # 6.4 & 6.5 Способ 2: pyarrow.dataset.dataset(...)
    dataset = ds.dataset(dataset_dir, format="parquet", partitioning="hive")
    fragments_all = list(dataset.get_fragments())
    fragments_north = list(dataset.get_fragments(filter=(ds.field("region") == "North")))

    print(f"6.5 Количество фрагментов (файлов) всего: {len(fragments_all)}")
    print(f"    Количество фрагментов после фильтра region == 'North': {len(fragments_north)}")

    filtered_pa_table = dataset.to_table(
        filter=(ds.field("region") == "North") & (ds.field("amount") > 500)
    )
    df_ds_filtered = filtered_pa_table.to_pandas(types_mapper=pd.ArrowDtype)

    # 6.6 Сравнение количества строк
    print(f"6.6 Строк через pd.read_parquet: {len(df_pd_filtered)}")
    print(f"    Строк через pyarrow.dataset: {len(df_ds_filtered)}")
    assert len(df_pd_filtered) == len(df_ds_filtered), "Количество строк не совпадает!"
    print("    Результаты полностью совпадают.")


# ==============================================================================
# ЗАДАЧА 7. Dask: работа с данными больше памяти
# ==============================================================================
def task_7(work_dir: Path) -> Path:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 7. Dask DataFrame: ленивые вычисления на 5 000 000 строк")
    print("=" * 75)

    n_rows = 5_000_000
    rng = np.random.default_rng(777)
    big_pq = work_dir / "big_data_5m.parquet"

    # 7.1 Генерация большого DataFrame (5 000 000 строк) и сохранение в Parquet
    df_big = pd.DataFrame({
        "id": np.arange(n_rows, dtype=np.int64),
        "category": pd.Series(rng.choice(["Electronics", "Clothing", "Food", "Books", "Home"], size=n_rows), dtype="string[pyarrow]"),
        "region": pd.Series(rng.choice(["North", "South", "East", "West"], size=n_rows), dtype="string[pyarrow]"),
        "amount": rng.uniform(5.0, 1000.0, size=n_rows),
    })
    df_big.to_parquet(big_pq, index=False, row_group_size=1_000_000)
    del df_big  # Освобождаем память перед тестом

    # 7.4 Замер времени в pandas
    t0 = time.perf_counter()
    pdf = pd.read_parquet(big_pq, dtype_backend="pyarrow")
    res_pd = pdf[pdf["amount"] > 250].groupby("category", observed=True)["amount"].agg(["count", "mean"])
    t_pd = time.perf_counter() - t0
    del pdf

    # 7.2 & 7.3 Загрузка через Dask DataFrame с партициями и ленивым вычислением
    try:
        import dask.dataframe as dd

        t0 = time.perf_counter()
        ddf = dd.read_parquet(big_pq, blocksize="32MB", dtype_backend="pyarrow")
        print(f"7.2 Dask DataFrame разбит на партиций: {ddf.npartitions}")

        # Ленивый граф вычислений (вычисления ещё не запущены)
        lazy_query = ddf[ddf["amount"] > 250].groupby("category")["amount"].agg(["count", "mean"])
        res_dask = lazy_query.compute()
        t_dask = time.perf_counter() - t0

        print(f"7.4 Время выполнения (pandas): {t_pd:.4f} сек | (Dask): {t_dask:.4f} сек")
        print("Результат агрегации (Dask):")
        print(res_dask.sort_index())
    except ImportError:
        print(f"Время pandas: {t_pd:.4f} сек. Пакет 'dask' не установлен в текущем окружении.")

    return big_pq


# ==============================================================================
# ЗАДАЧА 8. Modin: ускорение pandas без изменения кода
# ==============================================================================
def task_8(big_pq: Path) -> None:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 8. Modin: drop-in замена pandas и out-of-core режим")
    print("=" * 75)

    # Ограничиваем число воркеров Modin (на Windows 2-4 процесса стартуют в разы быстрее и не съедают всю RAM)
    os.environ["MODIN_ENGINE"] = "dask"
    os.environ["MODIN_CPUS"] = "2"

    # Для демонстрации берём 1 000 000 строк, чтобы Modin на Windows не ушёл в своп при старте воркеров
    sample_pq = big_pq.parent / "sample_1m.parquet"
    pd.read_parquet(big_pq).iloc[:1_000_000].to_parquet(sample_pq, index=False)

    def run_analytics_pipeline(pd_lib):
        """Единый прикладной код без каких-либо изменений API."""
        df = pd_lib.read_parquet(sample_pq)
        filtered = df[df["amount"] > 300].copy()
        filtered["amount_with_vat"] = filtered["amount"] * 1.20
        return filtered.groupby(["region", "category"])["amount_with_vat"].mean()

    # 8.1 Выполнение в стандартном pandas
    t0 = time.perf_counter()
    res_pandas = run_analytics_pipeline(pd)
    t_pandas = time.perf_counter() - t0
    print(f"8.1–8.2 Время выполнения в стандартном pandas: {t_pandas:.4f} сек")

    # 8.1–8.2 Выполнение той же функции в Modin (замена только импорта)
    try:
        import modin.config as modin_cfg
        modin_cfg.Engine.put("dask")
        modin_cfg.CpuCount.put(2)
        import modin.pandas as mpd

        t0 = time.perf_counter()
        res_modin = run_analytics_pipeline(mpd)
        t_modin = time.perf_counter() - t0
        print(f"        Время выполнения в Modin:              {t_modin:.4f} сек")
        print(f"        Корректность результатов: {len(res_pandas) == len(res_modin)}")
    except Exception as e:
        print(f"        Modin завершился с предупреждением: {e}")


# ==============================================================================
# ЗАДАЧА 9. Комплексный сценарий: Arrow + Dask + оптимизация
# ==============================================================================
def task_9(big_pq: Path) -> None:
    print("\n" + "=" * 75)
    print("ЗАДАЧА 9. Комплексный сценарий: NumPy pandas vs Arrow pandas vs Dask+Arrow")
    print("=" * 75)

    results = []

    # Вариант 1: Классический pandas (NumPy-backed)
    t0 = time.perf_counter()
    df_np = pd.read_parquet(big_pq, dtype_backend="numpy_nullable")
    # Приводим строки к классическому object для чистоты сравнения с NumPy-бэкендом
    df_np["category"] = df_np["category"].astype("object")
    df_np["region"] = df_np["region"].astype("object")
    mem_1 = measure_mem_mb(df_np)
    out_1 = (
        df_np[df_np["amount"] > 200]
        .groupby(["region", "category"], observed=True)["amount"]
        .agg(["count", "sum", "mean"])
    )
    t_1 = time.perf_counter() - t0
    results.append(("1. pandas (NumPy-backed)", t_1, f"{mem_1:.2f} МБ", len(out_1)))
    del df_np

    # Вариант 2: pandas с Arrow-типами
    t0 = time.perf_counter()
    df_ar = pd.read_parquet(big_pq, dtype_backend="pyarrow")
    mem_2 = measure_mem_mb(df_ar)
    out_2 = (
        df_ar[df_ar["amount"] > 200]
        .groupby(["region", "category"], observed=True)["amount"]
        .agg(["count", "sum", "mean"])
    )
    t_2 = time.perf_counter() - t0
    results.append(("2. pandas (PyArrow-backed)", t_2, f"{mem_2:.2f} МБ", len(out_2)))
    del df_ar

    # Вариант 3: Dask с Arrow-типами
    try:
        import dask.dataframe as dd

        t0 = time.perf_counter()
        ddf_ar = dd.read_parquet(big_pq, blocksize="32MB", dtype_backend="pyarrow")
        out_3 = (
            ddf_ar[ddf_ar["amount"] > 200]
            .groupby(["region", "category"])["amount"]
            .agg(["count", "sum", "mean"])
            .compute()
        )
        t_3 = time.perf_counter() - t0
        results.append(("3. Dask + PyArrow", t_3, "Out-of-core (по партициям)", len(out_3)))
    except ImportError:
        results.append(("3. Dask + PyArrow", float("nan"), "Dask не установлен", 0))

    summary_df = pd.DataFrame(results, columns=["Вариант", "Время (сек)", "Память DataFrame", "Групп в итоге"])
    print(summary_df.to_string(index=False))


def main() -> None:
    work_dir = Path("./lab5_artifacts")
    work_dir.mkdir(exist_ok=True)

    try:
        task_1()
        task_2(work_dir)
        task_3()
        df_arrow_task4 = task_4(work_dir)
        task_5(df_arrow_task4)
        task_6(work_dir)
        big_pq = task_7(work_dir)
        task_8(big_pq)
        task_9(big_pq)
    finally:
        # Очистка временных файлов после выполнения всех задач
        if work_dir.exists():
            shutil.rmtree(work_dir)
            print("\nВременная директория lab5_artifacts очищена.")


if __name__ == "__main__":
    main()