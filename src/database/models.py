"""
src/database/models.py

SQLAlchemy ORM models (section 21 of the spec).

Built on SQLAlchemy rather than raw sqlite3 so the exact same model
definitions work against SQLite today and MySQL later — only the
`database.url` value in config.yaml needs to change (e.g. to
`mysql+pymysql://user:pass@host/db`), plus installing the matching driver.

Privacy note (section 22): we do not store patient names or any other
directly-identifying field. `users.name` is an optional local nickname
the user gives their own session/profile, not a real-world identity field.
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), nullable=True)  # optional local nickname, not PII
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    reports = relationship("Report", back_populates="user", cascade="all, delete-orphan")


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(20), nullable=False)
    upload_time = Column(DateTime, default=dt.datetime.utcnow)
    extraction_status = Column(String(30), default="pending")  # pending|success|failed|partial

    user = relationship("User", back_populates="reports")
    parameters = relationship("Parameter", back_populates="report", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="report", cascade="all, delete-orphan")


class Parameter(Base):
    __tablename__ = "parameters"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(Integer, ForeignKey("reports.id"), nullable=False)
    parameter_name = Column(String(100), nullable=False)
    value = Column(Float, nullable=True)               # normalized value
    unit = Column(String(30), nullable=True)            # normalized unit
    original_value = Column(String(50), nullable=True)  # as extracted (string, pre-cleaning)
    original_unit = Column(String(30), nullable=True)
    source = Column(String(20), default="ocr")           # ocr|csv|manual
    confidence = Column(String(20), default="unknown")   # high|medium|low|unknown

    report = relationship("Report", back_populates="parameters")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(Integer, ForeignKey("reports.id"), nullable=False)
    model_name = Column(String(60), nullable=False)
    model_version = Column(String(20), nullable=False)
    prediction = Column(String(30), nullable=True)   # e.g. "Elevated Risk" / "Insufficient Data"
    probability = Column(Float, nullable=True)        # model-estimated positive-class probability
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    report = relationship("Report", back_populates="predictions")


class ModelMetadata(Base):
    __tablename__ = "model_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(60), nullable=False)
    version = Column(String(20), nullable=False)
    algorithm = Column(String(60), nullable=True)
    dataset = Column(String(255), nullable=True)
    metrics = Column(Text, nullable=True)  # JSON-encoded metrics dict
    created_at = Column(DateTime, default=dt.datetime.utcnow)
