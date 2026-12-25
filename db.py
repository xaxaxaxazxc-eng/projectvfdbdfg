"""База данных SQLite для хранения задач, шагов и времени в фокусе."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

DB_PATH = Path(__file__).parent / "planner.db"


def today_str() -> str:
    """Возвращает сегодняшнюю дату в формате YYYY-MM-DD."""
    return datetime.now().strftime("%Y-%m-%d")


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Открывает соединение с базой данных и гарантированно закрывает его."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Создаёт или обновляет таблицы базы данных."""
    with get_connection() as conn:
        # Если осталась старая таблица от ранней версии без новых колонок — пересоздаём
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(tasks)").fetchall()
        }
        if cols and "deadline_label" not in cols:
            conn.execute("DROP TABLE IF EXISTS tasks")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                deadline_label TEXT NOT NULL DEFAULT 'Без срока',
                estimated_minutes INTEGER NOT NULL DEFAULT 25,
                priority_rank INTEGER NOT NULL DEFAULT 100,
                why_selected TEXT NOT NULL DEFAULT '',
                steps_json TEXT NOT NULL DEFAULT '[]',
                is_done INTEGER NOT NULL DEFAULT 0,
                is_focus INTEGER NOT NULL DEFAULT 0,
                created_date TEXT NOT NULL,
                done_date TEXT DEFAULT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_stats (
                stat_date TEXT PRIMARY KEY,
                focus_minutes INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS form_draft (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                raw_tasks TEXT NOT NULL DEFAULT '',
                urgent_text TEXT NOT NULL DEFAULT '',
                important_text TEXT NOT NULL DEFAULT '',
                hard_text TEXT NOT NULL DEFAULT ''
            )
            """
        )


def _row_to_task(row: sqlite3.Row) -> dict:
    """Превращает строку SQLite в удобный словарь Python."""
    return {
        "id": row["id"],
        "title": row["title"],
        "deadline_label": row["deadline_label"],
        "estimated_minutes": row["estimated_minutes"],
        "priority_rank": row["priority_rank"],
        "why_selected": row["why_selected"],
        "steps": json.loads(row["steps_json"]),
        "is_done": bool(row["is_done"]),
        "is_focus": bool(row["is_focus"]),
        "created_date": row["created_date"],
        "done_date": row["done_date"],
    }


def save_form_draft(raw_tasks: str, urgent_text: str, important_text: str, hard_text: str) -> None:
    """Сохраняет последний ввод с первого экрана."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO form_draft (id, raw_tasks, urgent_text, important_text, hard_text)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                raw_tasks = excluded.raw_tasks,
                urgent_text = excluded.urgent_text,
                important_text = excluded.important_text,
                hard_text = excluded.hard_text
            """,
            (raw_tasks, urgent_text, important_text, hard_text),
        )


def get_form_draft() -> dict:
    """Возвращает последний сохранённый текст с первого экрана."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM form_draft WHERE id = 1").fetchone()
    if not row:
        return {"raw_tasks": "", "urgent_text": "", "important_text": "", "hard_text": ""}
    return {
        "raw_tasks": row["raw_tasks"],
        "urgent_text": row["urgent_text"],
        "important_text": row["important_text"],
        "hard_text": row["hard_text"],
    }


def replace_prioritized_tasks(parsed_tasks: list[dict]) -> None:
    """Сохраняет новый приоритетный список задач, оставляя уже выполненные в истории."""
    today = today_str()
    with get_connection() as conn:
        conn.execute("DELETE FROM tasks WHERE is_done = 0")
        for idx, item in enumerate(parsed_tasks):
            steps = [
                {"title": s["title"], "minutes": s["minutes"], "done": False}
                for s in item.get("steps", [])
            ]
            conn.execute(
                """
                INSERT INTO tasks (
                    title, deadline_label, estimated_minutes, priority_rank,
                    why_selected, steps_json, is_done, is_focus, created_date
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    item["title"],
                    item.get("deadline_label", "Без срока"),
                    int(item.get("estimated_minutes", 25)),
                    int(item.get("priority_rank", idx + 1)),
                    item.get("why_selected", ""),
                    json.dumps(steps, ensure_ascii=False),
                    1 if idx == 0 else 0,
                    today,
                ),
            )


def add_single_task(
    title: str,
    deadline_label: str,
    estimated_minutes: int,
    why_selected: str,
    steps: list[dict],
) -> int:
    """Добавляет одну новую задачу в список и при отсутствии фокуса ставит её в фокус."""
    today = today_str()
    with get_connection() as conn:
        has_focus = conn.execute(
            "SELECT 1 FROM tasks WHERE is_done = 0 AND is_focus = 1"
        ).fetchone()
        max_rank_row = conn.execute(
            "SELECT COALESCE(MAX(priority_rank), 0) AS max_r FROM tasks WHERE is_done = 0"
        ).fetchone()
        next_rank = int(max_rank_row["max_r"]) + 1
        step_items = [
            {"title": s["title"], "minutes": s["minutes"], "done": False}
            for s in steps
        ]
        cursor = conn.execute(
            """
            INSERT INTO tasks (
                title, deadline_label, estimated_minutes, priority_rank,
                why_selected, steps_json, is_done, is_focus, created_date
            )
            VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                title,
                deadline_label,
                int(estimated_minutes),
                next_rank,
                why_selected,
                json.dumps(step_items, ensure_ascii=False),
                0 if has_focus else 1,
                today,
            ),
        )
        return int(cursor.lastrowid)


def get_all_tasks() -> list[dict]:
    """Возвращает все задачи: активные по приоритету, затем выполненные."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM tasks
            ORDER BY is_done ASC, priority_rank ASC, id ASC
            """
        ).fetchall()
    return [_row_to_task(row) for row in rows]


def get_task(task_id: int) -> dict | None:
    """Возвращает одну задачу по id."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _row_to_task(row) if row else None


def set_focus_task(task_id: int) -> None:
    """Делает выбранную активную задачу фокусной."""
    with get_connection() as conn:
        conn.execute("UPDATE tasks SET is_focus = 0")
        conn.execute("UPDATE tasks SET is_focus = 1 WHERE id = ? AND is_done = 0", (task_id,))


def cycle_focus_task() -> int | None:
    """Переключает фокус на следующую активную задачу по приоритету."""
    with get_connection() as conn:
        active = conn.execute(
            "SELECT id, is_focus FROM tasks WHERE is_done = 0 ORDER BY priority_rank ASC, id ASC"
        ).fetchall()
        if not active:
            return None
        ids = [r["id"] for r in active]
        current_idx = next((i for i, r in enumerate(active) if r["is_focus"] == 1), -1)
        next_id = ids[(current_idx + 1) % len(ids)]
        conn.execute("UPDATE tasks SET is_focus = 0")
        conn.execute("UPDATE tasks SET is_focus = 1 WHERE id = ?", (next_id,))
        return next_id


def pick_focus_for_budget(budget_minutes: int) -> int | None:
    """Выбирает самую приоритетную активную задачу, подходящую под бюджет времени."""
    with get_connection() as conn:
        active = conn.execute(
            "SELECT id, estimated_minutes FROM tasks WHERE is_done = 0 ORDER BY priority_rank ASC, id ASC"
        ).fetchall()
        if not active:
            return None
        fitting = [r["id"] for r in active if r["estimated_minutes"] <= budget_minutes]
        chosen_id = fitting[0] if fitting else active[0]["id"]
        conn.execute("UPDATE tasks SET is_focus = 0")
        conn.execute("UPDATE tasks SET is_focus = 1 WHERE id = ?", (chosen_id,))
        return chosen_id


def toggle_task_done(task_id: int) -> None:
    """Переключает статус выполнения задачи и при необходимости переносит фокус."""
    today = today_str()
    with get_connection() as conn:
        row = conn.execute("SELECT is_done, is_focus FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            return
        new_done = 0 if row["is_done"] else 1
        done_date = today if new_done else None
        new_focus = 0 if new_done else row["is_focus"]
        conn.execute(
            "UPDATE tasks SET is_done = ?, is_focus = ?, done_date = ? WHERE id = ?",
            (new_done, new_focus, done_date, task_id),
        )
        # Если закрыли текущую фокусную задачу — переводим фокус на следующую активную
        if new_done and row["is_focus"]:
            nxt = conn.execute(
                "SELECT id FROM tasks WHERE is_done = 0 ORDER BY priority_rank ASC, id ASC LIMIT 1"
            ).fetchone()
            if nxt:
                conn.execute("UPDATE tasks SET is_focus = 1 WHERE id = ?", (nxt["id"],))


def toggle_step_done(task_id: int, step_index: int) -> None:
    """Отмечает или снимает галочку у шага внутри задачи."""
    with get_connection() as conn:
        row = conn.execute("SELECT steps_json FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            return
        steps = json.loads(row["steps_json"])
        if 0 <= step_index < len(steps):
            steps[step_index]["done"] = not bool(steps[step_index].get("done", False))
            conn.execute(
                "UPDATE tasks SET steps_json = ? WHERE id = ?",
                (json.dumps(steps, ensure_ascii=False), task_id),
            )


def replace_first_step(task_id: int, title: str, minutes: int) -> None:
    """Заменяет первый шаг задачи на ещё более маленький микрошаг."""
    with get_connection() as conn:
        row = conn.execute("SELECT steps_json FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            return
        steps = json.loads(row["steps_json"])
        new_step = {"title": title, "minutes": int(minutes), "done": False}
        if steps:
            steps[0] = new_step
        else:
            steps = [new_step]
        conn.execute(
            "UPDATE tasks SET steps_json = ? WHERE id = ?",
            (json.dumps(steps, ensure_ascii=False), task_id),
        )


def delete_task(task_id: int) -> None:
    """Удаляет задачу и при необходимости назначает новый фокус."""
    with get_connection() as conn:
        row = conn.execute("SELECT is_focus FROM tasks WHERE id = ?", (task_id,)).fetchone()
        conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        if row and row["is_focus"]:
            nxt = conn.execute(
                "SELECT id FROM tasks WHERE is_done = 0 ORDER BY priority_rank ASC, id ASC LIMIT 1"
            ).fetchone()
            if nxt:
                conn.execute("UPDATE tasks SET is_focus = 1 WHERE id = ?", (nxt["id"],))


def add_focus_minutes(minutes: int) -> None:
    """Прибавляет отработанные минуты к сегодняшней статистике."""
    if minutes <= 0:
        return
    today = today_str()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO daily_stats (stat_date, focus_minutes)
            VALUES (?, ?)
            ON CONFLICT(stat_date) DO UPDATE SET
                focus_minutes = daily_stats.focus_minutes + excluded.focus_minutes
            """,
            (today, int(minutes)),
        )


def get_today_stats() -> dict:
    """Возвращает статистику за сегодня: сделанные задачи, всего задач, минуты в фокусе."""
    today = today_str()
    with get_connection() as conn:
        stat_row = conn.execute(
            "SELECT focus_minutes FROM daily_stats WHERE stat_date = ?", (today,)
        ).fetchone()
        focus_minutes = int(stat_row["focus_minutes"]) if stat_row else 0

        done_today = int(
            conn.execute(
                "SELECT COUNT(*) AS cnt FROM tasks WHERE is_done = 1 AND done_date = ?",
                (today,),
            ).fetchone()["cnt"]
        )
        active_count = int(
            conn.execute("SELECT COUNT(*) AS cnt FROM tasks WHERE is_done = 0").fetchone()["cnt"]
        )
    return {
        "focus_minutes": focus_minutes,
        "done_today": done_today,
        "active_count": active_count,
        "total_today": done_today + active_count,
    }
