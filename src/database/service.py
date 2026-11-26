"""
src/database/service.py

Thin service layer between Streamlit pages and the ORM. Pages should call
these functions rather than importing SQLAlchemy models directly — this
keeps the UI decoupled from the schema and gives us one place to enforce
the privacy rule that raw report files are never persisted to the DB.
"""

from __future__ import annotations

import json
from typing import Optional

from src.database.db import get_session
from src.database.models import Report, Parameter, Prediction, ModelMetadata


def create_report(filename: str, file_type: str, user_id: Optional[int] = None) -> int:
    with get_session() as session:
        report = Report(filename=filename, file_type=file_type, user_id=user_id, extraction_status="pending")
        session.add(report)
        session.commit()
        session.refresh(report)
        return report.id


def update_report_status(report_id: int, status: str) -> None:
    with get_session() as session:
        report = session.get(Report, report_id)
        if report:
            report.extraction_status = status
            session.commit()


def save_parameters(report_id: int, parameters: list[dict]) -> None:
    """`parameters` is a list of dicts shaped like:
    {name, value, unit, original_value, original_unit, source, confidence}
    """
    with get_session() as session:
        for p in parameters:
            session.add(
                Parameter(
                    report_id=report_id,
                    parameter_name=p.get("name"),
                    value=p.get("value"),
                    unit=p.get("unit"),
                    original_value=str(p.get("original_value")) if p.get("original_value") is not None else None,
                    original_unit=p.get("original_unit"),
                    source=p.get("source", "ocr"),
                    confidence=p.get("confidence", "unknown"),
                )
            )
        session.commit()


def save_prediction(report_id: int, model_name: str, model_version: str, prediction: str, probability: Optional[float]) -> None:
    with get_session() as session:
        session.add(
            Prediction(
                report_id=report_id,
                model_name=model_name,
                model_version=model_version,
                prediction=prediction,
                probability=probability,
            )
        )
        session.commit()


def save_model_metadata(model_name: str, version: str, algorithm: str, dataset: str, metrics: dict) -> None:
    with get_session() as session:
        session.add(
            ModelMetadata(
                model_name=model_name,
                version=version,
                algorithm=algorithm,
                dataset=dataset,
                metrics=json.dumps(metrics),
            )
        )
        session.commit()


def get_history(limit: int = 50) -> list[dict]:
    with get_session() as session:
        reports = (
            session.query(Report)
            .order_by(Report.upload_time.desc())
            .limit(limit)
            .all()
        )
        result = []
        for r in reports:
            result.append(
                {
                    "id": r.id,
                    "filename": r.filename,
                    "file_type": r.file_type,
                    "upload_time": r.upload_time,
                    "extraction_status": r.extraction_status,
                    "predictions": [
                        {
                            "model_name": p.model_name,
                            "prediction": p.prediction,
                            "probability": p.probability,
                        }
                        for p in r.predictions
                    ],
                }
            )
        return result


def delete_all_history() -> None:
    """Section 22 requires a delete-history option. This removes reports
    and (via cascade) their parameters and predictions."""
    with get_session() as session:
        session.query(Report).delete()
        session.commit()


def delete_report(report_id: int) -> None:
    with get_session() as session:
        report = session.get(Report, report_id)
        if report:
            session.delete(report)
            session.commit()
