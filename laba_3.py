import os
import gc
import time
import shutil
import sqlite3
import tracemalloc
from datetime import datetime

import numpy as np
import pandas as pd

try:
    from sqlalchemy import create_engine, text
    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False


# ==============================================================================
# ЗАДАЧА 1. Настройка подключения sqlite3 и первичное чтение
# ==============================================================================
def task_1():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 1: Создание БД test.db, работа с таблицами School и Teacher")
    print("=" * 70)

    if os.path.exists("test.db"):
        os.remove("test.db")

    conn = sqlite3.connect("test.db")
    cur = conn.cursor()

    # 1.1 Создание таблиц School и Teacher из файла SQL.txt
    with open("SQL.txt", "r", encoding="utf-8") as f:
        cur.executescript(f.read())

    # 1.2 Вывод версии БД SQLite
    cur.execute("SELECT sqlite_version();")
    version = cur.fetchone()[0]
    print(f"1.2 Версия SQLite: {version}\n")

    # 1.3 Расчёт и обновление опыта работы (Experience) всем учителям
    cur.execute("SELECT Teacher_Id, Joining_Date FROM Teacher;")
    ref_date = datetime(2026, 12, 5)
    for t_id, j_date_str in cur.fetchall():
        j_date = datetime.strptime(j_date_str, "%Y-%m-%d")
        exp_years = (
            ref_date.year
            - j_date.year
            - ((ref_date.month, ref_date.day) < (j_date.month, j_date.day))
        )
        cur.execute(
            "UPDATE Teacher SET Experience = ? WHERE Teacher_Id = ?;",
            (exp_years, t_id),
        )
    conn.commit()

    # 1.4А Раздельный вывод по школам и учителям
    print("--- 1.4А Данные по школе ---")
    cur.execute("SELECT School_Id, School_Name, Place_Count FROM School;")
    for s_id, s_name, p_count in cur.fetchall():
        print(f"ID школы: {s_id}")
        print(f"Название школы: {s_name}")
        print(f"Количество мест: {p_count}\n")

    print("--- 1.4А Данные по учителю ---")
    cur.execute(
        """
        SELECT Teacher_Id, Teacher_Name, School_Id, Joining_Date,
               Speciality, Salary, Experience
        FROM Teacher;
        """
    )
    for t in cur.fetchall():
        print(f"ID Учителя: {t[0]}")
        print(f"Имя учителя: {t[1]}")
        print(f"ID школы: {t[2]}")
        print(f"Дата начала работы: {t[3]}")
        print(f"Специализация: {t[4]}")
        print(f"Зарплата: {t[5]}")
        print(f"Опыт работы: {t[6]}\n")

    # 1.4Б Объединённый вывод через INNER JOIN
    print("--- 1.4Б Объединённые данные (Teacher + School) ---")
    cur.execute(
        """
        SELECT t.Teacher_Id, t.Teacher_Name, t.School_Id, s.School_Name,
               t.Joining_Date, t.Speciality, t.Salary, t.Experience
        FROM Teacher t
        JOIN School s ON t.School_Id = s.School_Id
        ORDER BY t.Teacher_Id;
        """
    )
    for r in cur.fetchall():
        print(f"• ID Учителя: {r[0]}")
        print(f"• Имя учителя: {r[1]}")
        print(f"• ID школы: {r[2]}")
        print(f"• Название школы: {r[3]}")
        print(f"• Дата начала работы: {r[4]}")
        print(f"• Специализация: {r[5]}")
        print(f"• Зарплата: {r[6]}")
        print(f"• Опыт работы: {r[7]}\n")

    conn.close()


# ==============================================================================
# ЗАДАЧА 2. Подключение через sqlite3 и pandas (Students.db -> task2.xlsx)
# ==============================================================================
def task_2():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 2: Работа с Students.db, таблица Cars и экспорт в task2.xlsx")
    print("=" * 70)

    # Копируем исходный файл, чтобы не нарушать его при повторных запусках
    shutil.copy("Students.db", "Students_work.db")
    conn = sqlite3.connect("Students_work.db")

    # 2.3 Выгрузка таблицы Students в DataFrame
    df_students = pd.read_sql("SELECT * FROM Students", conn)
    print("Исходная таблица Students:")
    print(df_students, "\n")

    # 2.4 Добавление 3 новых студентов
    new_students = pd.DataFrame(
        {
            "Student_id": [205, 206, 207],
            "Student_name": ["Дмитрий", "Елена", "Максим"],
            "School_id": [1, 2, 3],
        }
    )
    new_students.to_sql("Students", conn, if_exists="append", index=False)

    # 2.5 Создание таблицы Cars (Car, Student_Id) и добавление автомобилей
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS Cars;")
    cur.execute(
        """
        CREATE TABLE Cars (
            Car TEXT NOT NULL,
            Student_Id INTEGER NOT NULL,
            FOREIGN KEY (Student_Id) REFERENCES Students(Student_id)
        );
        """
    )
    cars_df = pd.DataFrame(
        {
            "Car": ["Toyota Camry", "Kia Rio", "Hyundai Solaris"],
            "Student_Id": [205, 206, 207],
        }
    )
    cars_df.to_sql("Cars", conn, if_exists="append", index=False)

    # 2.6 Вывод результата JOIN и сохранение в task2.xlsx
    df_result = pd.read_sql(
        """
        SELECT s.Student_name AS Student_Name, c.Car
        FROM Students s
        JOIN Cars c ON s.Student_id = c.Student_Id
        ORDER BY s.Student_id;
        """,
        conn,
    )
    print("Результат выборки (Student_Name, Car):")
    print(df_result)
    df_result.to_excel("task2.xlsx", index=False)
    print("Файл task2.xlsx успешно сохранён.")
    conn.close()


# ==============================================================================
# ЗАДАЧА 3. Настройка подключения SQLAlchemy и первичное чтение (lab.db)
# ==============================================================================
def task_3():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 3: Создание lab.db, таблицы employees и чтение методами pandas")
    print("=" * 70)

    if os.path.exists("lab.db"):
        os.remove("lab.db")

    np.random.seed(42)
    n_emp = 50_000
    departments = ["IT", "Analytics", "Marketing", "Sales", "HR", "Finance"]
    df_employees = pd.DataFrame(
        {
            "id": np.arange(1, n_emp + 1),
            "name": [f"Сотрудник_{i}" for i in range(1, n_emp + 1)],
            "department": np.random.choice(departments, size=n_emp),
            "salary": np.random.randint(45000, 250000, size=n_emp),
            "hire_date": (
                pd.to_datetime("2015-01-01")
                + pd.to_timedelta(np.random.randint(0, 4000, size=n_emp), unit="D")
            ).strftime("%Y-%m-%d"),
        }
    )

    if HAS_SQLALCHEMY:
        engine = create_engine("sqlite:///lab.db")
        # 3.3 Наполнение таблицы через to_sql
        df_employees.to_sql(
            "employees", engine, if_exists="replace", index=False, chunksize=5000, method="multi"
        )
        # 3.4 Чтение через read_sql_table и read_sql_query
        df_table = pd.read_sql_table("employees", engine)
        df_query = pd.read_sql_query("SELECT * FROM employees LIMIT 5;", engine)
        print(f"Прочитано через read_sql_table: {len(df_table)} строк.")
        print("Первые 5 строк через read_sql_query:")
        print(df_query)
        engine.dispose()
    else:
        conn = sqlite3.connect("lab.db")
        df_employees.to_sql(
            "employees", conn, if_exists="replace", index=False, chunksize=5000, method="multi"
        )
        df_query = pd.read_sql_query("SELECT * FROM employees LIMIT 5;", conn)
        print("SQLAlchemy не установлена, использован sqlite3. Первые 5 строк:")
        print(df_query)
        conn.close()


# ==============================================================================
# ЗАДАЧА 4. Параметризованные запросы и фильтрация (Push-down)
# ==============================================================================
def task_4():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 4: Параметризованные запросы и сравнение фильтрации SQL vs pandas")
    print("=" * 70)

    target_dept = "Analytics"
    min_sal = 180_000

    con = create_engine("sqlite:///lab.db") if HAS_SQLALCHEMY else sqlite3.connect("lab.db")

    # Подход 1: Загрузить всю таблицу в pandas и отфильтровать
    tracemalloc.start()
    t0 = time.perf_counter()
    df_all = pd.read_sql_query("SELECT * FROM employees", con)
    df_pd = df_all[(df_all["department"] == target_dept) & (df_all["salary"] >= min_sal)]
    t_pd = time.perf_counter() - t0
    _, peak_pd = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Подход 2: Параметризованная фильтрация на стороне SQL
    tracemalloc.start()
    t0 = time.perf_counter()
    if HAS_SQLALCHEMY:
        stmt = text(
            "SELECT * FROM employees WHERE department = :dept AND salary >= :min_sal"
        ).bindparams(dept=target_dept, min_sal=min_sal)
        df_sql = pd.read_sql_query(stmt, con)
    else:
        df_sql = pd.read_sql_query(
            "SELECT * FROM employees WHERE department = :dept AND salary >= :min_sal",
            con,
            params={"dept": target_dept, "min_sal": min_sal},
        )
    t_sql = time.perf_counter() - t0
    _, peak_sql = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Найдено записей: {len(df_sql)}")
    print(f"Фильтрация в pandas: {t_pd * 1000:.2f} мс | Пиковая память: {peak_pd / 1024:.2f} КБ")
    print(f"Фильтрация в SQL:    {t_sql * 1000:.2f} мс | Пиковая память: {peak_sql / 1024:.2f} КБ")

    if HAS_SQLALCHEMY:
        con.dispose()
    else:
        con.close()


# ==============================================================================
# ЗАДАЧА 5. Chunking: чтение больших таблиц по частям (2 000 000 строк)
# ==============================================================================
def task_5():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 5: Chunking на таблице из 2 000 000 строк")
    print("=" * 70)

    conn = sqlite3.connect("lab.db")
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS events;")
    cur.execute(
        """
        CREATE TABLE events (
            event_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            amount REAL NOT NULL
        );
        """
    )
    conn.commit()

    # 5.1 Генерация 2 000 000 строк батчами по 250 000
    n_events = 2_000_000
    batch_size = 250_000
    event_types = np.array(["view", "click", "add_to_cart", "purchase"])
    np.random.seed(42)

    for start in range(0, n_events, batch_size):
        ids = np.arange(start + 1, start + batch_size + 1)
        u_ids = np.random.randint(1, 100_000, size=batch_size)
        e_types = event_types[np.random.randint(0, 4, size=batch_size)]
        amounts = np.round(np.random.uniform(10.0, 5000.0, size=batch_size), 2)
        cur.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?);",
            zip(ids.tolist(), u_ids.tolist(), e_types.tolist(), amounts.tolist()),
        )
        del ids, u_ids, e_types, amounts
        gc.collect()
    conn.commit()

    # 5.2 Полное чтение в память
    tracemalloc.start()
    t0 = time.perf_counter()
    df_full = pd.read_sql_query("SELECT * FROM events", conn)
    agg_full = df_full.groupby("event_type")["amount"].agg(["count", "sum", "mean"])
    t_full = time.perf_counter() - t0
    _, mem_full = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del df_full
    gc.collect()

    # 5.3 Чтение по частям (chunksize=100_000)
    tracemalloc.start()
    t0 = time.perf_counter()
    stats = {}
    for chunk in pd.read_sql_query(
        "SELECT event_type, amount FROM events", conn, chunksize=100_000
    ):
        grp = chunk.groupby("event_type")["amount"].agg(["count", "sum"])
        for etype, row in grp.iterrows():
            stats.setdefault(etype, {"count": 0, "sum": 0.0})
            stats[etype]["count"] += int(row["count"])
            stats[etype]["sum"] += float(row["sum"])
    agg_chunk = pd.DataFrame.from_dict(stats, orient="index")
    agg_chunk["mean"] = agg_chunk["sum"] / agg_chunk["count"]
    t_chunk = time.perf_counter() - t0
    _, mem_chunk = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 5.4 SQL-агрегация напрямую в БД
    t0 = time.perf_counter()
    agg_sql = pd.read_sql_query(
        """
        SELECT event_type, COUNT(amount) AS count, SUM(amount) AS sum, AVG(amount) AS mean
        FROM events
        GROUP BY event_type
        ORDER BY event_type;
        """,
        conn,
    ).set_index("event_type")
    t_sql = time.perf_counter() - t0

    print(f"Полное чтение:     {t_full:.3f} с | Пиковая память: {mem_full / (1024**2):.2f} МБ")
    print(f"Чтение чанками:    {t_chunk:.3f} с | Пиковая память: {mem_chunk / (1024**2):.2f} МБ")
    print(f"SQL GROUP BY:      {t_sql:.3f} с")
    print("\nРезультат агрегации (SQL):")
    print(agg_sql.round(2))
    conn.close()


# ==============================================================================
# ЗАДАЧА 6. Быстрая запись в БД (200 000 строк)
# ==============================================================================
def task_6():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 6: Сравнение скорости записи 200 000 строк в БД")
    print("=" * 70)

    n_rows = 200_000
    np.random.seed(42)
    df_write = pd.DataFrame(
        {
            "id": np.arange(1, n_rows + 1),
            "category": np.random.choice(["A", "B", "C", "D"], size=n_rows),
            "val1": np.random.randn(n_rows),
            "val2": np.random.randint(0, 1000, size=n_rows),
        }
    )

    conn = sqlite3.connect("lab.db")
    cur = conn.cursor()

    # 1. По умолчанию (method=None)
    t0 = time.perf_counter()
    df_write.to_sql("bench_default", conn, if_exists="replace", index=False)
    t_def = time.perf_counter() - t0

    # 2. method='multi' + chunksize=200 (учитывая лимит параметров SQLite)
    t0 = time.perf_counter()
    df_write.to_sql(
        "bench_multi", conn, if_exists="replace", index=False, method="multi", chunksize=200
    )
    t_multi = time.perf_counter() - t0

    # 3. Нативный bulk-insert через executemany
    t0 = time.perf_counter()
    cur.execute("DROP TABLE IF EXISTS bench_native;")
    cur.execute(
        "CREATE TABLE bench_native (id INTEGER, category TEXT, val1 REAL, val2 INTEGER);"
    )
    cur.executemany(
        "INSERT INTO bench_native VALUES (?, ?, ?, ?);",
        df_write.itertuples(index=False, name=None),
    )
    conn.commit()
    t_native = time.perf_counter() - t0

    # 6.3 Сравнение if_exists='replace' и if_exists='append'
    t0 = time.perf_counter()
    df_write.to_sql(
        "bench_mode", conn, if_exists="replace", index=False, method="multi", chunksize=200
    )
    t_rep = time.perf_counter() - t0

    t0 = time.perf_counter()
    df_write.to_sql(
        "bench_mode", conn, if_exists="append", index=False, method="multi", chunksize=200
    )
    t_app = time.perf_counter() - t0

    print(f"to_sql (по умолчанию):      {t_def:.3f} с")
    print(f"to_sql (method='multi'):    {t_multi:.3f} с")
    print(f"sqlite3 executemany:        {t_native:.3f} с")
    print(f"if_exists='replace':        {t_rep:.3f} с")
    print(f"if_exists='append':         {t_app:.3f} с")

    conn.close()
    return df_write


# ==============================================================================
# ЗАДАЧА 7. Схема, индексы и типы данных
# ==============================================================================
def task_7():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 7: Явная схема таблицы и влияние индекса на скорость SELECT")
    print("=" * 70)

    conn = sqlite3.connect("lab.db")
    cur = conn.cursor()

    # 7.1 Создание таблицы с явной схемой и ограничениями целостности
    cur.execute("DROP TABLE IF EXISTS orders_indexed;")
    cur.execute(
        """
        CREATE TABLE orders_indexed (
            order_id INTEGER PRIMARY KEY NOT NULL,
            customer_id INTEGER NOT NULL,
            status TEXT NOT NULL,
            total_amount REAL NOT NULL
        );
        """
    )

    n_ord = 500_000
    np.random.seed(42)
    orders_data = zip(
        range(1, n_ord + 1),
        np.random.randint(1, 50_000, size=n_ord).tolist(),
        np.random.choice(["new", "paid", "shipped", "cancelled"], size=n_ord).tolist(),
        np.round(np.random.uniform(100, 20000, size=n_ord), 2).tolist(),
    )
    cur.executemany("INSERT INTO orders_indexed VALUES (?, ?, ?, ?);", orders_data)
    conn.commit()

    # 7.3 Замер SELECT без индекса (Full Table Scan)
    t0 = time.perf_counter()
    for _ in range(10):
        pd.read_sql_query("SELECT * FROM orders_indexed WHERE customer_id = 12345;", conn)
    t_no_idx = (time.perf_counter() - t0) / 10

    # 7.2 Создание B-Tree индекса по customer_id
    cur.execute("CREATE INDEX idx_orders_customer ON orders_indexed(customer_id);")
    conn.commit()

    # 7.3 Замер SELECT с индексом (Index Seek)
    t0 = time.perf_counter()
    for _ in range(10):
        pd.read_sql_query("SELECT * FROM orders_indexed WHERE customer_id = 12345;", conn)
    t_with_idx = (time.perf_counter() - t0) / 10

    print(f"Среднее время SELECT без индекса: {t_no_idx * 1000:.3f} мс")
    print(f"Среднее время SELECT с индексом:   {t_with_idx * 1000:.3f} мс")
    print(f"Ускорение поиска по индексу:       в {t_no_idx / t_with_idx:.1f} раз")
    conn.close()


# ==============================================================================
# ЗАДАЧА 8. DuckDB: аналитика прямо по Parquet-файлу без загрузки в память
# ==============================================================================
def task_8(df_write: pd.DataFrame):
    print("\n" + "=" * 70)
    print("ЗАДАЧА 8: Аналитика в DuckDB по Parquet vs цепочка pandas -> SQLite -> pandas")
    print("=" * 70)

    conn = sqlite3.connect("lab.db")
    t0 = time.perf_counter()
    df_sqlite_res = pd.read_sql_query(
        """
        SELECT category, COUNT(*) AS cnt, AVG(val1) AS avg_v1, SUM(val2) AS sum_v2
        FROM bench_native
        GROUP BY category
        ORDER BY category;
        """,
        conn,
    )
    t_sqlite = time.perf_counter() - t0
    conn.close()

    if HAS_DUCKDB:
        # 8.1 Подключение к DuckDB и сохранение датафрейма в Parquet
        duck_con = duckdb.connect()
        df_write.to_parquet("bench_200k.parquet", index=False)

        # 8.2 - 8.3 Аналитический SQL прямо по файлу Parquet без импорта в pandas
        t0 = time.perf_counter()
        df_duck_res = duck_con.execute(
            """
            SELECT category, COUNT(*) AS cnt, AVG(val1) AS avg_v1, SUM(val2) AS sum_v2
            FROM 'bench_200k.parquet'
            GROUP BY category
            ORDER BY category;
            """
        ).df()
        t_duck = time.perf_counter() - t0
        duck_con.close()

        print(f"Цепочка SQLite -> pandas: {t_sqlite * 1000:.2f} мс")
        print(f"DuckDB -> Parquet -> df:  {t_duck * 1000:.2f} мс")
        print(df_duck_res)
    else:
        print("Библиотека duckdb не установлена в текущем окружении.")
        print(f"Результат агрегации через SQLite ({t_sqlite * 1000:.2f} мс):")
        print(df_sqlite_res)


# ==============================================================================
# ЗАДАЧА 9. Комплексный сценарий: ETL-пайплайн (Extract -> Transform -> Load)
# ==============================================================================
def task_9():
    print("\n" + "=" * 70)
    print("ЗАДАЧА 9: Комплексный ETL-пайплайн")
    print("=" * 70)

    conn = sqlite3.connect("lab.db")
    cur = conn.cursor()

    # 9.1 Extract: выборка только нужных столбцов с push-down фильтром по дате найма
    df_etl = pd.read_sql_query(
        """
        SELECT id, name, department, salary, hire_date
        FROM employees
        WHERE hire_date >= :min_hire_date;
        """,
        conn,
        params={"min_hire_date": "2018-01-01"},
    )
    print(f"Extract: извлечено {len(df_etl)} записей сотрудников (наём с 2018-01-01).")

    # 9.2 Transform: категоризация зарплаты и расчёт стажа работы
    df_etl["salary_category"] = pd.cut(
        df_etl["salary"],
        bins=[0, 80_000, 160_000, float("inf")],
        labels=["Junior / Base", "Middle / Standard", "Senior / High"],
    ).astype(str)

    hire_dt = pd.to_datetime(df_etl["hire_date"])
    df_etl["tenure_years"] = np.round(
        (pd.Timestamp("2026-12-05") - hire_dt).dt.days / 365.25, 1
    )

    # 9.3 Load: создание целевой таблицы с явной схемой и пакетная загрузка
    cur.execute("DROP TABLE IF EXISTS employees_enriched;")
    cur.execute(
        """
        CREATE TABLE employees_enriched (
            id INTEGER PRIMARY KEY NOT NULL,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            salary INTEGER NOT NULL,
            hire_date TEXT NOT NULL,
            salary_category TEXT NOT NULL,
            tenure_years REAL NOT NULL
        );
        """
    )
    cur.executemany(
        "INSERT INTO employees_enriched VALUES (?, ?, ?, ?, ?, ?, ?);",
        df_etl.itertuples(index=False, name=None),
    )
    conn.commit()

    # Итоговая аналитическая сводка
    df_summary = pd.read_sql_query(
        """
        SELECT department,
               salary_category,
               COUNT(*) AS emp_count,
               ROUND(AVG(salary), 0) AS avg_salary,
               ROUND(AVG(tenure_years), 1) AS avg_tenure_years
        FROM employees_enriched
        GROUP BY department, salary_category
        ORDER BY department, avg_salary;
        """,
        conn,
    )
    print("\nИтоговая агрегация витрины employees_enriched:")
    print(df_summary.to_string(index=False))
    conn.close()


if __name__ == "__main__":
    task_1()
    task_2()
    task_3()
    task_4()
    task_5()
    df_200k = task_6()
    task_7()
    task_8(df_200k)
    task_9()