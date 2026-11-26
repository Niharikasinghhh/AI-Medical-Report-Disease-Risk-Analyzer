import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.database.service import create_report, save_parameters, update_report_status
from src.extraction.parameter_extractor import (
    extract_parameters_from_text,
    extract_parameters_from_csv_row,
)
from src.ocr.pdf_extractor import extract_text_from_pdf
from src.ocr.image_processor import preprocess_image
from src.ocr.ocr_engine import run_ocr
from src.preprocessing.cleaning import clean_parameters
from src.utils.config import get_config, get_disclaimer
from src.utils.logger import friendly_error, get_logger
from src.utils.validators import validate_upload
from PIL import Image

logger = get_logger(__name__)

st.set_page_config(page_title="Upload Report", page_icon="📤", layout="wide")
st.title("📤 Upload Report")
st.warning(get_disclaimer())
st.info("Upload one patient medical report (PDF/image) or a single-patient CSV row. The five Kaggle training datasets belong in the project's datasets folder; do not upload a multi-row training CSV here.")

config = get_config()
allowed_ext = [e.lstrip(".") for e in config["uploads"]["allowed_extensions"]]

uploaded_file = st.file_uploader(
    f"Choose a file ({', '.join(allowed_ext).upper()})",
    type=allowed_ext,
)

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    validation = validate_upload(tmp_path, uploaded_file.name)

    if not validation.is_valid:
        st.error(validation.reason)
    else:
        ext = Path(uploaded_file.name).suffix.lower()
        report_id = create_report(filename=uploaded_file.name, file_type=ext.lstrip("."))
        st.session_state["current_report_id"] = report_id

        cleaned = []
        warnings: list[str] = []

        try:
            with st.spinner("Extracting report contents..."):
                if ext == ".pdf":
                    result = extract_text_from_pdf(tmp_path)
                    warnings.extend(result.warnings)
                    extracted = extract_parameters_from_text(result.text)
                    st.session_state["extracted_text"] = result.text
                    cleaned = clean_parameters(extracted)

                elif ext in (".jpg", ".jpeg", ".png"):
                    image = Image.open(tmp_path)
                    processed = preprocess_image(image)
                    ocr_result = run_ocr(processed)
                    if ocr_result.mean_confidence >= 0 and ocr_result.mean_confidence < config["ocr"]["min_confidence"]:
                        warnings.append(
                            f"Overall OCR confidence is low ({ocr_result.mean_confidence:.0f}%). "
                            "Please verify every extracted value carefully."
                        )
                    extracted = extract_parameters_from_text(ocr_result.text)
                    st.session_state["extracted_text"] = ocr_result.text
                    cleaned = clean_parameters(extracted)

                elif ext == ".csv":
                    df = pd.read_csv(tmp_path)
                    if df.empty:
                        raise ValueError("The CSV file contains no rows.")
                    if len(df) > 1:
                        raise ValueError(
                            "This looks like a multi-row training dataset. "
                            "Keep Kaggle training CSVs in the project's datasets folder. "
                            "For Upload Report, provide a CSV containing only one patient's measurements."
                        )
                    all_extracted = []
                    for _, row in df.iterrows():
                        all_extracted.extend(extract_parameters_from_csv_row(row.to_dict()))
                    cleaned = clean_parameters(all_extracted)

                else:
                    raise ValueError(f"Unsupported file type: {ext}")

            if not cleaned:
                warnings.append(
                    "No recognized medical parameters were found in this file. "
                    "You can still enter values manually on the Extracted Parameters page."
                )

            update_report_status(report_id, "success" if cleaned else "partial")
            save_parameters(
                report_id,
                [
                    {
                        "name": c.name,
                        "value": c.value,
                        "unit": c.unit,
                        "original_value": c.original_value,
                        "original_unit": c.original_unit,
                        "source": c.source,
                        "confidence": c.confidence,
                    }
                    for c in cleaned
                ],
            )

            st.session_state["cleaned_parameters"] = [c.__dict__ for c in cleaned]
            st.session_state["ocr_warnings"] = warnings

            st.success(f"Extraction complete — {len(cleaned)} parameter(s) recognized.")
            for w in warnings:
                st.warning(w)

            st.info("Continue to the **Extracted Parameters** page (sidebar) to review and correct values.")

        except Exception as exc:
            update_report_status(report_id, "failed")
            msg = friendly_error(
                "We couldn't process this file. It may be corrupted, unsupported, or contain no readable text.",
                exc,
            )
            st.error(msg)
            logger.exception(f"Upload processing failed for {uploaded_file.name}")

        finally:
            # tmp_path was only ever read from — never modified — per section 4.
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass

with st.expander("Sample report text (for testing)"):
    st.code(
        "Glucose       : 145 mg/dL\n"
        "HbA1c         : 6.8 %\n"
        "Cholesterol   : 220 mg/dL\n"
        "Hemoglobin    : 13.2 g/dL\n"
        "WBC           : 8,200\n"
        "Platelets     : 250,000\n"
        "Creatinine    : 1.1 mg/dL",
        language="text",
    )
    st.caption("Save this as a .txt/.pdf or type it into a CSV to test the extraction pipeline.")
