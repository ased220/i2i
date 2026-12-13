"""Независимая проверка ответов по исходным Parquet, без индекса модели."""

import argparse
import hashlib
from pathlib import Path

import duckdb

from .snapshot import sql_path


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(data: Path, results: Path) -> dict:
    stats = {}
    with duckdb.connect(config={"threads": 5, "memory_limit": "4GB"}) as db:
        run = db.execute
        run("SET enable_progress_bar=false")

        def require_empty(query, reason):
            bad = run(f"SELECT * FROM ({query}) AS test LIMIT 1").fetchone()
            if bad is not None:
                raise ValueError(f"{reason} {bad}")

        for suffix, table in [("_extra", "full_set"), ("", "subset")]:
            path = results / f"answer{suffix}.csv"
            with path.open("r", encoding="utf-8") as file:
                if file.readline().rstrip("\r\n") != "request_id,item_ids":
                    raise ValueError(f"Неверный заголовок {path}")
            if not suffix and path.stat().st_size > 5_000_000:
                raise ValueError("Превышен лимит Stepik")
            source = sql_path(data / f"requests{suffix}.parquet")
            run(f"""CREATE TEMP TABLE {table} AS
                    SELECT request_id, coalesce(item_ids,'') AS ids
                    FROM read_csv({sql_path(path)}, header=true, all_varchar=true,
                                  delim=',', strict_mode=true)""")
            require_empty(
                f"""(SELECT request_id FROM {table} EXCEPT ALL SELECT request_id FROM {source})
                              UNION ALL (SELECT request_id FROM {source} EXCEPT ALL
                                         SELECT request_id FROM {table})""",
                "Состав запросов",
            )
            require_empty(
                f"""SELECT * FROM {table}
                              WHERE NOT regexp_full_match(ids,'(-?[0-9]+( -?[0-9]+){{0,9}})?')""",
                "Неверный формат item_ids",
            )
            stats[path.name] = dict(
                rows=run(f"SELECT count(*) FROM {table}").fetchone()[0],
                bytes=path.stat().st_size,
                sha256=checksum(path),
            )
        require_empty(
            "SELECT * FROM subset EXCEPT ALL SELECT * FROM full_set",
            "Ответы для общих запросов расходятся",
        )
        run(f"""CREATE TEMP TABLE c AS SELECT item_id AS i, microcat_id AS m, region_id AS r
                FROM {sql_path(data / "catalog.parquet")}""")
        run(f"""CREATE TEMP TABLE requests AS
                SELECT request_id, user_id AS u, anchor_item_id AS a, m,r,
                       CASE WHEN ids='' THEN []::INTEGER[]
                            ELSE string_split(ids,' ')::INTEGER[] END AS items
                FROM full_set JOIN {sql_path(data / "requests_extra.parquet")} USING(request_id)
                LEFT JOIN c ON anchor_item_id=i""")
        require_empty(
            """SELECT request_id FROM requests WHERE r IS NULL OR
                         len(items)<>list_unique(items) OR list_contains(items,a)""",
            "Неверный anchor, повтор или неизвестный регион",
        )
        run("CREATE TEMP TABLE preds AS SELECT request_id,u,m,r,unnest(items) AS i FROM requests")
        require_empty(
            """SELECT request_id,p.i FROM preds p LEFT JOIN c USING(i)
                         WHERE c.i IS NULL OR p.m IS DISTINCT FROM c.m OR p.r IS DISTINCT FROM c.r""",
            "Отсутствие в каталоге или несовпадение группы",
        )
        run(f"""CREATE TEMP TABLE blocked AS
                SELECT DISTINCT user_id AS u, item_id AS i
                FROM {sql_path(data / "history.parquet")}
                WHERE event_type='first_text_message' AND event_time_offset_us<0""")
        require_empty(
            "SELECT request_id,i FROM preds JOIN blocked USING(u,i)", "Был контакт с продавцом"
        )
        # Проверить полноту коротких списков без декартова произведения всех запросов.
        require_empty(
            """SELECT request_id,c.i FROM (SELECT * FROM requests WHERE len(items)<10) q
                         JOIN c USING(m,r) ANTI JOIN blocked USING(u,i)
                         WHERE i<>a AND NOT list_contains(items,i)""",
            "Короткий список при наличии допустимых вариантов",
        )
        for name, table in [("answer.csv", "subset"), ("answer_extra.csv", "full_set")]:
            lengths = run(f"""SELECT len(items),count(*) FROM requests
                              JOIN {table} USING(request_id) GROUP BY 1 ORDER BY 1""").fetchall()
            stats[name]["lengths"] = dict(lengths)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("."))
    args = parser.parse_args()
    print(check(args.data, args.results))
