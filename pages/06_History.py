import streamlit as st

from src.database.service import get_history, delete_all_history, delete_report
from src.utils.config import get_disclaimer

st.set_page_config(page_title="History", page_icon="🗂️", layout="wide")
st.title("🗂️ History")
st.warning(get_disclaimer())

st.caption(
    "Section 22 (Privacy): raw report files are never stored — only extracted "
    "parameters and screening results. You can delete this history at any time."
)

history = get_history()

if not history:
    st.info("No past analyses yet.")
else:
    for record in history:
        with st.expander(f"{record['filename']} — {record['upload_time']:%Y-%m-%d %H:%M} ({record['extraction_status']})"):
            if record["predictions"]:
                for p in record["predictions"]:
                    prob = f" ({p['probability']*100:.0f}%)" if p["probability"] is not None else ""
                    st.write(f"**{p['model_name'].replace('_', ' ').title()}**: {p['prediction']}{prob}")
            else:
                st.caption("No screening was run for this report.")

            if st.button("Delete this record", key=f"delete_{record['id']}"):
                delete_report(record["id"])
                st.rerun()

    st.markdown("---")
    if st.button("🗑️ Delete ALL history", type="secondary"):
        delete_all_history()
        st.success("All history deleted.")
        st.rerun()
