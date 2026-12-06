"""Undo / recovery engine.

An undo is a recalculation, not a deletion.  The effective transaction freezes
the ledger at the moment it starts: every batch committed by then is replayed,
including batches submitted while the recovery was calculating.  The selected
batch is skipped and all other batches are applied with their original
instructions **in ledger order, one batch at a time**.  Negativity is checked
after every batch boundary: the first batch that produces any negative price
fails the whole recovery, even if a later batch's ``set`` instruction would
overwrite that negative price.  On failure the whole recovery is rolled back
and the current prices and adjustment ledger are left untouched; the attempt
does not consume the one successful-undo allowance.

The sample database allows only one successful undo.  Re-submitting the same
batch returns the first successful result from the cache; any other batch is
rejected afterwards.
"""
from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Callable

import db

PauseHook = Callable[[str], None]


def _success_result(
    *,
    batch: sqlite3.Row,
    product_rows: list[sqlite3.Row],
    before: dict[int, int],
    after: dict[int, int],
    snapshot_batch_id: int,
    later_batches: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "status": "success",
        "batch_id": batch["id"],
        "title": batch["title"],
        "effective_at": db.utc_now(),
        "snapshot_batch_id": snapshot_batch_id,
        "message": "撤销成功：选中批次已略过，生效时已提交的其余调价按原指令重算。",
        "before_products": [
            {"id": r["id"], "sku": r["sku"], "name": r["name"], "price_cents": before[r["id"]]}
            for r in product_rows
        ],
        "after_products": [
            {
                "id": r["id"],
                "sku": r["sku"],
                "name": r["name"],
                "price_cents": after[r["id"]],
                "change_cents": after[r["id"]] - before[r["id"]],
            }
            for r in product_rows
        ],
        "later_batches": later_batches,
    }


def _cached_result(conn: sqlite3.Connection, batch_id: int) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT result_json FROM undo_results WHERE batch_id = ?", (batch_id,)
    ).fetchone()
    if row is None:
        return None
    result = json.loads(row["result_json"])
    return {
        **result,
        "status": "cached",
        "cache_note": "同批重交：返回首次成功的结果，未改动任何数据。",
    }


def _success_record(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM undo_results ORDER BY created_at, batch_id LIMIT 1").fetchone()


def _record_attempt(
    conn: sqlite3.Connection,
    *,
    batch_id: int,
    status: str,
    message: str,
    result: dict[str, Any] | None,
) -> None:
    db.record_attempt(
        conn, batch_id=batch_id, status=status, message=message, result=result
    )


def undo_batch(
    db_path: str | os.PathLike[str],
    batch_id: int,
    *,
    pause_hook: PauseHook | None = None,
) -> tuple[dict[str, Any], int]:
    """Undo one batch. Returns ``(result, http_status)``.

    ``pause_hook`` runs after the provisional phase and before the effective
    transaction; tests use it to commit another batch during the recovery.
    """
    pause = pause_hook or (lambda phase: None)

    # ---- Phase 1: provisional, read-only calculation ---------------------
    conn = db.connect(db_path)
    try:
        batch = db.batch_by_id(conn, batch_id)
        if batch is None:
            raise db.ValidationError(
                f"批次 #{batch_id} 不存在。", details={"batch_id": batch_id}, http_status=404
            )
        if batch["status"] == "revoked" and _cached_result(conn, batch_id) is None:
            raise db.ValidationError(
                f"批次 #{batch_id} 已撤销。", http_status=409
            )
        if _cached_result(conn, batch_id) is None:
            already = _success_record(conn)
            if already is not None:
                raise db.ValidationError(
                    "样例库仅允许成功撤销一批；本库已成功撤销批次 "
                    f"#{already['batch_id']}，无法再撤销批次 #{batch_id}。",
                    details={
                        "batch_id": batch_id,
                        "already_undone_batch_id": already["batch_id"],
                    },
                    http_status=409,
                )
        # Provisional sequential recalculation (read-only).  The authoritative
        # per-batch check runs again inside the effective transaction against
        # the frozen snapshot, because batches may be committed during the
        # pause below.
        provisional_rows = db.products(conn)
        db.replay_with_first_negative(
            conn, exclude_batch_id=batch_id, product_rows=provisional_rows
        )
        start_max_batch_id = int(
            conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM batches").fetchone()["m"]
        )
    finally:
        conn.close()

    pause("calculated")

    # ---- Phase 2: effective transaction, serialized with submissions -----
    conn = db.connect(db_path)
    try:
        with db.write_transaction(conn):
            batch = db.batch_by_id(conn, batch_id)
            if batch is None:
                raise db.ValidationError(f"批次 #{batch_id} 在撤销途中不存在。", http_status=404)

            cached = _cached_result(conn, batch_id)
            if cached is not None:
                attempt_id = db.record_attempt(
                    conn, batch_id=batch_id, status="cached",
                    message=cached["cache_note"], result=cached,
                )
                return {**cached, "attempt_id": attempt_id}, 200

            if batch["status"] != "committed":
                raise db.ValidationError("批次状态已变化，不能撤销。", http_status=409)
            already = _success_record(conn)
            if already is not None:
                message = f"样例库仅允许成功撤销一批；本库已成功撤销批次 #{already['batch_id']}。"
                rejected = {
                    "status": "rejected",
                    "batch_id": batch_id,
                    "already_undone_batch_id": already["batch_id"],
                    "message": message,
                }
                attempt_id = db.record_attempt(
                    conn, batch_id=batch_id, status="rejected",
                    message=message, result=rejected,
                )
                return {**rejected, "attempt_id": attempt_id}, 409

            product_rows = db.products(conn)
            # The snapshot is frozen here, inside the write transaction.  All
            # batches submitted during the calculation are committed and thus
            # included; the selected batch is skipped.  The replay is checked
            # at every batch boundary so a negative reached at an earlier
            # batch cannot be concealed by a later SET that repairs it.
            snapshot_batch_id = int(
                conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM batches").fetchone()["m"]
            )
            after, first_failure = db.replay_with_first_negative(
                conn,
                max_batch_id=snapshot_batch_id,
                exclude_batch_id=batch_id,
                product_rows=product_rows,
            )
            if first_failure is not None:
                error_batch_id = int(first_failure["batch_id"])
                error_batch_title = first_failure["title"]
                negative = first_failure["negative_prices"]
                message = (
                    "撤销整批退回：略过选中批次后，按撤销生效前已提交的调价顺序逐批重算，"
                    f"在首个出错批次 #{error_batch_id}《{error_batch_title}》重算后出现负价；"
                    "即使后续批次的设价能把该商品覆盖回正数，也以首个出错批次为准整次退回。"
                    "现价与调价流水保持原样，本次退回不占用唯一一次成功撤销机会。"
                )
                rollback = {
                    "status": "rolled_back",
                    "batch_id": batch_id,
                    "title": batch["title"],
                    "message": message,
                    # The negative products at the FIRST failing batch.  The
                    # top-level field stays for existing clients/tests; the
                    # structured first_error_batch carries the failing batch.
                    "negative_prices": negative,
                    "first_error_batch": {
                        "batch_id": error_batch_id,
                        "title": error_batch_title,
                        "negative_prices": negative,
                    },
                    "current_prices_unchanged": True,
                    "undo_quota_consumed": False,
                    "snapshot_batch_id": snapshot_batch_id,
                }
                attempt_id = db.record_attempt(
                    conn, batch_id=batch_id, status="rolled_back",
                    message=message, result=rollback,
                )
                return {**rollback, "attempt_id": attempt_id}, 200

            # Before and after must be derived from the SAME cutoff batch:
            # ``before`` is the frozen ledger including the selected batch,
            # ``after`` is the same cutoff with that batch skipped.
            before = db.replay_prices(
                conn, max_batch_id=snapshot_batch_id
            )
            later = [
                b for b in db.latest_batches_after(conn, batch_id)
                if b["id"] > start_max_batch_id
            ]
            result = _success_result(
                batch=batch,
                product_rows=product_rows,
                before=before,
                after=after,
                snapshot_batch_id=snapshot_batch_id,
                later_batches=later,
            )
            revoked_at = db.utc_now()
            result["revoked_at"] = revoked_at
            attempt_id = db.record_attempt(
                conn, batch_id=batch_id, status="success",
                message=result["message"], result=result,
            )
            result["attempt_id"] = attempt_id
            conn.execute(
                "UPDATE batches SET status = 'revoked', revoked_at = ? "
                "WHERE id = ? AND status = 'committed'",
                (revoked_at, batch_id),
            )
            conn.execute(
                "INSERT INTO undo_results (batch_id, result_json, created_at) VALUES (?, ?, ?)",
                (batch_id, json.dumps(result, ensure_ascii=False), revoked_at),
            )
            return result, 200
    finally:
        conn.close()


def undo_attempts(db_path: str | os.PathLike[str], limit: int = 20) -> list[dict[str, Any]]:
    conn = db.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM undo_attempts ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "id": row["id"],
                "batch_id": row["batch_id"],
                "status": row["status"],
                "message": row["message"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]
    finally:
        conn.close()
