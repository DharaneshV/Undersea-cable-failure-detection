"""Transactional telemetry, incident history and downloadable reports."""
from datetime import datetime, timezone
from functools import lru_cache
import os
from threading import Lock

import pandas as pd
from sqlalchemy import (
    JSON, Column, Integer, LargeBinary, MetaData, String, Table, UniqueConstraint,
    create_engine, select, text,
)

from config import FEATURES, NORMAL_PROFILES, SEQ_LEN
from incidents import IncidentTracker


metadata = MetaData()
samples = Table(
    "telemetry", metadata,
    Column("cable", String, primary_key=True),
    Column("sequence", Integer, primary_key=True),
    Column("stamp", String, nullable=False),
    Column("reading", JSON, nullable=False),
    Column("frame", JSON, nullable=False),
    Column("state", JSON, nullable=False),
    UniqueConstraint("cable", "stamp"),
)
events = Table(
    "incidents", metadata,
    Column("cable", String, primary_key=True),
    Column("sequence", Integer, primary_key=True),
    Column("detail", JSON, nullable=False),
)
reports = Table(
    "reports", metadata,
    Column("id", String, primary_key=True),
    Column("created", String, nullable=False),
    Column("source", String, nullable=False),
    Column("format", String, nullable=False),
    Column("content", LargeBinary, nullable=False),
)


_initialization = Lock()


def database():
    with _initialization:
        return _engine(os.getenv("DATABASE_URL", "sqlite:///monitor.sqlite3"))


@lru_cache(maxsize=1)
def _engine(url):
    engine = create_engine(url, pool_pre_ping=True)
    metadata.create_all(engine)
    return engine


def live_history(cable, limit=200, before=None):
    with database().begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        else:
            conn.exec_driver_sql("BEGIN")
        history = {}
        for key, table, field in (("readings", samples, samples.c.frame),
                                  ("incidents", events, events.c.detail)):
            query = select(field).where(table.c.cable == cable)
            if before is not None:
                query = query.where(table.c.sequence < before)
            history[key] = list(conn.scalars(query.order_by(table.c.sequence.desc()).limit(limit)))
        history["readings"].reverse()
        return history


def after(cable, cursor):
    query = select(samples.c.frame).where(
        samples.c.cable == cable, samples.c.sequence > cursor
    ).order_by(samples.c.sequence).limit(200)
    with database().connect() as conn:
        return list(conn.scalars(query))


def ingest(cable, timestamp, reading, detector, severity_of):
    """Serialize each cable's writes, including its window and incident transitions."""
    stamp = timestamp.astimezone(timezone.utc).isoformat(timespec="microseconds")
    with database().begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:cable))"), {"cable": cable})
        else:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        same_cable = samples.c.cable == cable
        last = conn.execute(select(samples).where(same_cable).order_by(
            samples.c.sequence.desc()).limit(1)).first()
        if last and stamp <= last.stamp:
            duplicate = conn.execute(select(samples.c.reading, samples.c.frame).where(
                same_cable, samples.c.stamp == stamp)).first()
            if duplicate and duplicate.reading == reading:
                return duplicate.frame
            raise ValueError("Expected a newer timestamp or an identical retry")

        sequence = last.sequence + 1 if last else 1
        state = last.state if last else {}
        tracker = IncidentTracker()
        tracker.active = state.get("active")
        tracker.pending = state.get("pending")
        tracker.count = state.get("count", 0)
        active_id = state.get("incident")
        interrupted = None
        start = state.get("start", sequence)
        if last and (reading["cable_domain_id"] != last.reading["cable_domain_id"]
                     or (timestamp - datetime.fromisoformat(last.stamp)).total_seconds() > 30):
            start = sequence
            tracker = IncidentTracker()
            if active_id:
                interrupted = close_incident(conn, cable, active_id, last.stamp, "interrupted")
                active_id = None

        remaining = max(0, SEQ_LEN - (sequence - start))
        frame = {**reading, "timestamp": stamp, "index": sequence, "cable": cable,
                 "warming_up": remaining, "anomaly_score": None, "threshold": detector.threshold,
                 "is_fault": False, "is_warning": False, "new_fault": None,
                 "updated_fault": None, "closed_fault": interrupted}
        if not remaining:
            history = list(conn.scalars(select(samples.c.reading).where(same_cable)
                                        .order_by(samples.c.sequence.desc()).limit(SEQ_LEN)))
            row = detector.predict(pd.DataFrame(history[::-1] + [reading])).iloc[-1]
            score = float(row.anomaly_score)
            fault = score > detector.threshold
            diagnosis = row.fault_diagnosis if fault else None
            frame.update(anomaly_score=score, is_fault=fault, is_warning=0.05 < score <= detector.threshold,
                         fault_diagnosis=row.fault_diagnosis, recon_error=float(row.recon_error))
            opened = tracker.update(diagnosis, critical=fault and score > 0.70)
            revision = opened and active_id is not None and sequence - active_id < SEQ_LEN
            if active_id and (tracker.active is None or (opened and not revision)):
                frame["closed_fault"] = close_incident(conn, cable, active_id, stamp, "resolved")
                active_id = None
            if opened:
                names = NORMAL_PROFILES if detector.electrical_only else FEATURES[:-1]
                errors = {key: float(row.get(f"err_{key}", 0)) for key in names}
                top = sorted(errors, key=errors.get, reverse=True)[:2]
                detail = {"_idx": sequence, "timestamp": stamp, "fault_type": diagnosis,
                          "severity": severity_of(score, detector.threshold)[0],
                          "anomaly_score": score, "status": "open",
                          "estimated_distance_m": None, "location_source": "unavailable",
                          "xai_text": " | ".join(f"{key}: {errors[key]:.4f}" for key in top)}
                if revision:
                    match = incident_key(cable, active_id)
                    original = conn.scalar(select(events.c.detail).where(match))
                    detail.update(_idx=active_id, timestamp=original["timestamp"])
                    conn.execute(events.update().where(match).values(detail=detail))
                    frame["updated_fault"] = detail
                else:
                    active_id = sequence
                    conn.execute(events.insert().values(cable=cable, sequence=sequence, detail=detail))
                    frame["new_fault"] = detail
        state = {**vars(tracker), "incident": active_id, "start": start}
        conn.execute(samples.insert().values(cable=cable, sequence=sequence, stamp=stamp,
                                             reading=reading, frame=frame, state=state))
        return frame


def incident_key(cable, sequence):
    return (events.c.cable == cable) & (events.c.sequence == sequence)


def close_incident(conn, cable, sequence, stamp, status):
    match = incident_key(cable, sequence)
    detail = conn.scalar(select(events.c.detail).where(match))
    detail.update(status=status, closed_at=stamp)
    conn.execute(events.update().where(match).values(detail=detail))
    return detail
