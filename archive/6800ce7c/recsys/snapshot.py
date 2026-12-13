"""Подготовка данных на указанную дату. Границы всех окон полуоткрытые."""

from pathlib import Path

import duckdb

DAY = 86400
SHARDS = 64


def sql_path(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def build(data: Path, out: Path, days_back: int, threads: int = 6) -> int:
    """Одно разбиение на диске. Каждая (microcat, region) целиком в одном шарде."""
    cutoff = -days_back * DAY
    out.mkdir(parents=True, exist_ok=False)
    with duckdb.connect(config={"threads": threads, "memory_limit": "5GB"}) as db:
        run = db.execute
        run("SET enable_progress_bar=false")
        run("SET preserve_insertion_order=false")
        run(f"SET temp_directory={sql_path(out / 'tmp')}")
        run(f"""
            CREATE VIEW history AS
            SELECT user_id AS u, item_id AS i,
                   floor(event_time_offset_us / 1000000.)::INT AS t,
                   CASE event_type WHEN 'view' THEN 0 WHEN 'favorite' THEN 1
                        WHEN 'first_text_message' THEN 2 ELSE error('unknown event') END::TINYINT AS k,
                   microcat_id AS m, region_id AS r, location_id AS l
            FROM read_parquet({sql_path(data / "history.parquet")})
        """)
        run(f"CREATE VIEW past AS SELECT * FROM history WHERE t < {cutoff}")
        if days_back:
            # У нас нет снимка активностей в прошлом. Даже при смене категории
            # выбираем только наблюдавшиеся к отсечению метаданные.
            run("""
                CREATE TABLE meta AS
                SELECT i, last_seen.m AS m, last_seen.r AS r, last_seen.l AS l
                FROM (SELECT i, max(struct_pack(t:=t, m:=m, r:=r, l:=l)) AS last_seen
                      FROM past GROUP BY i)
                WHERE last_seen.r IS NOT NULL
            """)
        else:
            run(f"""
                CREATE TABLE meta AS SELECT item_id AS i, microcat_id AS m,
                       region_id AS r, location_id AS l
                FROM read_parquet({sql_path(data / "catalog.parquet")})
                WHERE region_id IS NOT NULL
            """)
        run(f"""
            CREATE TABLE catalog AS
            WITH groups AS (
                SELECT m, r, (row_number() OVER (ORDER BY m, r))::INT AS g,
                       (hash(m,r) % {SHARDS})::INT AS shard
                FROM (SELECT DISTINCT m,r FROM meta)
            )
            SELECT i,l,g,shard FROM meta JOIN groups USING(m,r)
        """)
        run("DROP TABLE meta")
        if days_back:
            run(f"""
                CREATE TABLE anchors AS
                SELECT u, g, shard, max(struct_pack(t:=t,i:=i)).i AS a
                FROM past JOIN catalog USING(i)
                WHERE k=0 AND t >= {cutoff - 6 * 3600} GROUP BY u,g,shard
            """)
            # Будущие события входят исключительно в разметку. В движок
            # передаются только u и a. Группы без целей дают константный DCG=0.
            run(f"""
                CREATE TABLE labels AS
                WITH contacts AS (
                    SELECT u,i FROM history WHERE k=2 AND t < {cutoff + DAY}
                    GROUP BY u,i HAVING min(t) >= {cutoff}
                )
                SELECT u,g,list(i ORDER BY i) AS targets
                FROM contacts JOIN catalog USING(i) JOIN anchors USING(u,g)
                WHERE i<>a GROUP BY u,g
            """)
            run("""CREATE TABLE queries AS
                   SELECT u,a,shard,targets FROM anchors JOIN labels USING(u,g)""")
            total = run("SELECT count(*) FROM anchors").fetchone()[0]
        else:
            run(f"""
                CREATE TABLE queries AS
                SELECT request_id, user_id AS u, anchor_item_id AS a, shard
                FROM read_parquet({sql_path(data / "requests_extra.parquet")})
                LEFT JOIN catalog ON anchor_item_id=i
            """)
            total, known = run("SELECT count(*),count(shard) FROM queries").fetchone()
            if total != known:
                raise ValueError("Не найдены метаданные опорных объявлений")
        run(f"COPY queries TO {sql_path(out / 'queries.parquet')} (FORMAT parquet)")
        run(f"COPY catalog TO {sql_path(out / 'items.parquet')} (FORMAT parquet)")
        # Присоединяем по item_id, а не по историческому региону события:
        # иначе при переезде объявления можно пропустить сообщение пользователя.
        run(f"""
            COPY (
                SELECT u,i,({cutoff}-t)::INT AS age,k,shard
                FROM past JOIN catalog USING(i)
            ) TO {sql_path(out / "events")} (FORMAT parquet, PARTITION_BY (shard))
        """)
    (out / "total").write_text(str(total))
    return total
