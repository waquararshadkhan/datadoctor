"""DataDoctor: upload a messy CSV/Excel file, see what's wrong, download it clean."""
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from core import clean, profile

st.set_page_config(page_title="DataDoctor", page_icon="🩺", layout="wide")
st.title("🩺 DataDoctor")
st.caption("Upload a messy CSV or Excel file. Get a data-quality score, every issue explained, "
           "one-click fixes, the cleaned file, and the pandas code that reproduces it.")

SAMPLE = Path(__file__).parent / "sample_data" / "messy_orders.csv"

with st.sidebar:
    st.header("1. Load data")
    up = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])
    use_sample = st.button("Try the sample file (messy sales export)")
    st.header("2. Cleaning options")
    drop_dups = st.checkbox("Drop duplicate rows", True)
    fill_missing = st.checkbox("Fill blanks (median / most common)", True)
    cap_outliers = st.checkbox("Cap extreme outliers (3×IQR)", False)

if use_sample:
    st.session_state["src"] = "sample"
if up is not None:
    st.session_state["src"] = "upload"

src = st.session_state.get("src")
if src is None:
    st.info("Upload a file or click **Try the sample file** in the sidebar.")
    st.stop()


@st.cache_data
def load(data: bytes, name: str) -> pd.DataFrame:
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data), keep_default_na=False, na_values=[""])


if src == "upload" and up is not None:
    df = load(up.getvalue(), up.name)
    fname = up.name
else:
    df = load(SAMPLE.read_bytes(), SAMPLE.name)
    fname = SAMPLE.name

before = profile(df)
cleaned, log, code = clean(df, fill_missing=fill_missing, drop_dups=drop_dups,
                           cap_outliers=cap_outliers)
after = profile(cleaned)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{before.rows:,}", f"{after.rows - before.rows:+,}" if after.rows != before.rows else None)
c2.metric("Columns", before.cols)
c3.metric("Quality score before", f"{before.score:.0f}/100")
c4.metric("Quality score after", f"{after.score:.0f}/100", f"{after.score - before.score:+.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Issues found", "✅ Cleaned data", "📝 Cleaning log & code",
                                  "📊 Column explorer"])

with tab1:
    if not before.issues:
        st.success("No issues found. This file is already clean.")
    else:
        issues = pd.DataFrame([i.__dict__ for i in before.issues])
        issues.columns = ["Column", "Issue", "Affected", "Detail", "Suggested fix"]
        st.dataframe(issues, width="stretch", hide_index=True)
        fig = px.bar(issues.groupby("Issue", as_index=False)["Affected"].sum()
                     .sort_values("Affected"), x="Affected", y="Issue", orientation="h",
                     title="Cells affected by issue type")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Raw data (first 50 rows)")
    st.dataframe(df.head(50), width="stretch")

with tab2:
    st.dataframe(cleaned.head(200), width="stretch")
    left = [i for i in after.issues if i.kind not in ("Extreme outliers",)]
    if left:
        st.warning("Still worth a human look: " +
                   "; ".join(f"{i.column} – {i.kind} ({i.count})" for i in left))
    stem = fname.rsplit(".", 1)[0]
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download cleaned CSV", cleaned.to_csv(index=False).encode(),
                       f"{stem}_clean.csv", "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        cleaned.to_excel(xw, sheet_name="cleaned", index=False)
        pd.DataFrame({"change": log}).to_excel(xw, sheet_name="cleaning_log", index=False)
        pd.DataFrame([i.__dict__ for i in before.issues]).to_excel(xw, sheet_name="issues_found", index=False)
    d2.download_button("⬇️ Download Excel (data + log + issues)", buf.getvalue(),
                       f"{stem}_clean.xlsx")

with tab3:
    st.subheader("What changed")
    for line in log or ["Nothing needed changing."]:
        st.markdown(f"- {line}")
    st.subheader("Reproduce it in pandas")
    st.code("\n".join(code), language="python")

with tab4:
    col = st.selectbox("Column", cleaned.columns)
    s = cleaned[col]
    if pd.api.types.is_numeric_dtype(s):
        st.plotly_chart(px.histogram(cleaned, x=col, nbins=40), width="stretch")
        st.write(s.describe().to_frame().T)
    elif pd.api.types.is_datetime64_any_dtype(s):
        st.plotly_chart(px.histogram(cleaned, x=col), width="stretch")
    else:
        vc = s.value_counts().head(20).reset_index()
        vc.columns = [col, "count"]
        st.plotly_chart(px.bar(vc, x=col, y="count"), width="stretch")
