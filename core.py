"""DataDoctor core: profile a messy table, fix it, and log every change.

Kept free of Streamlit so it can be tested and reused from a script.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "-", "--", "?", "missing"}
CURRENCY_RE = re.compile(r"^\s*[-+]?\s*[₹$€£]?\s*[-+]?[\d,]*\.?\d+\s*%?\s*$")


@dataclass
class Issue:
    column: str
    kind: str
    count: int
    detail: str
    fix: str


@dataclass
class Report:
    rows: int
    cols: int
    issues: list[Issue] = field(default_factory=list)
    score: float = 100.0


# ---------------------------------------------------------------- detection
def _is_text(s: pd.Series) -> bool:
    """True for text columns in both pandas 2 (object) and pandas 3 (str dtype)."""
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _null_mask(s: pd.Series) -> pd.Series:
    if _is_text(s):
        return s.isna() | s.astype(str).str.strip().str.lower().isin(NULL_TOKENS)
    return s.isna()


def _looks_numeric(s: pd.Series) -> float:
    """Share of non-null text values that parse as numbers once ₹,$ and commas go."""
    v = s.dropna().astype(str).str.strip()
    v = v[~v.str.lower().isin(NULL_TOKENS)]
    if v.empty:
        return 0.0
    return v.str.match(CURRENCY_RE.pattern).mean()


def _looks_date(s: pd.Series) -> float:
    v = s.dropna().astype(str).str.strip()
    v = v[~v.str.lower().isin(NULL_TOKENS)]
    if v.empty or v.str.match(CURRENCY_RE.pattern).mean() > 0.5:
        return 0.0
    parsed = pd.to_datetime(v, errors="coerce", dayfirst=True, format="mixed")
    return parsed.notna().mean()


def _case_variants(s: pd.Series) -> dict[str, list[str]]:
    """Groups like {'delhi': ['Delhi', ' delhi', 'DELHI']}."""
    v = s.dropna().astype(str)
    groups: dict[str, set[str]] = {}
    for raw in v.unique():
        key = re.sub(r"\s+", " ", raw.strip().lower())
        groups.setdefault(key, set()).add(raw)
    return {k: sorted(g) for k, g in groups.items() if len(g) > 1}


def profile(df: pd.DataFrame) -> Report:
    rep = Report(rows=len(df), cols=df.shape[1])
    cells = max(df.size, 1)
    bad_cells = 0

    dups = int(df.duplicated().sum())
    if dups:
        rep.issues.append(Issue("(all)", "Duplicate rows", dups,
                                f"{dups} rows are exact copies of another row", "Drop duplicates"))
        bad_cells += dups * df.shape[1]

    for c in df.columns:
        s = df[c]
        nulls = int(_null_mask(s).sum())
        if nulls:
            hidden = nulls - int(s.isna().sum())
            extra = f" ({hidden} written as text like 'NA' or '-')" if hidden else ""
            rep.issues.append(Issue(c, "Missing values", nulls,
                                    f"{nulls/len(df):.0%} empty{extra}",
                                    "Fill (median / mode) or drop rows"))
            bad_cells += nulls

        if _is_text(s):
            num_share = _looks_numeric(s)
            if num_share >= 0.8:
                rep.issues.append(Issue(c, "Numbers stored as text", int(s.notna().sum()),
                                        f"{num_share:.0%} of values are numbers with ₹/$/commas",
                                        "Convert to number"))
                bad_cells += int(s.notna().sum()) // 4
                continue
            date_share = _looks_date(s)
            if date_share >= 0.8:
                fmts = (s.dropna().astype(str).str.replace(r"\d", "9", regex=True)
                        .str.replace(r"[A-Za-z]+", "Mon", regex=True).nunique())
                rep.issues.append(Issue(c, "Dates stored as text", int(s.notna().sum()),
                                        f"{fmts} different date formats", "Convert to date"))
                bad_cells += int(s.notna().sum()) // 4
                continue
            ws = int((s.dropna().astype(str) != s.dropna().astype(str).str.strip()).sum())
            if ws:
                rep.issues.append(Issue(c, "Extra spaces", ws, "Leading/trailing spaces",
                                        "Trim text"))
                bad_cells += ws
            variants = _case_variants(s.where(s.isna(), s.astype(str).str.strip()))
            if variants:
                n = sum(len(g) for g in variants.values())
                ex = "; ".join(" / ".join(g) for g in list(variants.values())[:2])
                rep.issues.append(Issue(c, "Inconsistent labels", n,
                                        f"Same value spelled differently, e.g. {ex}",
                                        "Standardise labels"))
                bad_cells += n

        if pd.api.types.is_numeric_dtype(s) and s.notna().sum() > 10:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                out = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())
                if out:
                    rep.issues.append(Issue(c, "Extreme outliers", out,
                                            f"Outside 3×IQR ({q1 - 3*iqr:,.1f} to {q3 + 3*iqr:,.1f})",
                                            "Review / cap"))
            if (s < 0).any() and any(k in c.lower() for k in ("qty", "quantity", "price", "amount", "revenue", "sales")):
                neg = int((s < 0).sum())
                rep.issues.append(Issue(c, "Negative values", neg,
                                        "Negative values in a column that should be positive",
                                        "Review"))
                bad_cells += neg

    rep.score = round(max(0.0, 100 * (1 - bad_cells / cells)), 1)
    return rep


# ---------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame, fill_missing: bool = True,
          drop_dups: bool = True, cap_outliers: bool = False) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Returns cleaned frame, a human log, and equivalent pandas code."""
    out = df.copy()
    log: list[str] = []
    code: list[str] = ["import pandas as pd", "df = pd.read_csv('your_file.csv')"]

    # 0. exact duplicates, removed before anything else changes the rows
    if drop_dups:
        n = int(out.duplicated().sum())
        if n:
            out = out.drop_duplicates().reset_index(drop=True)
            log.append(f"Dropped {n} exact duplicate rows")
            code.append("df = df.drop_duplicates()")

    # 1. normalise hidden nulls
    for c in out.columns:
        if _is_text(out[c]):
            m = _null_mask(out[c]) & out[c].notna()
            if m.any():
                out.loc[m, c] = np.nan
                log.append(f"{c}: turned {int(m.sum())} text placeholders (NA, -, null) into real blanks")
    code.append("df = df.replace(r'^\\s*(?i:na|n/a|null|none|nan|-|--|\\?|missing)?\\s*$', pd.NA, regex=True)")

    # 2. trim + standardise labels, convert types
    for c in out.columns:
        s = out[c]
        if not _is_text(s):
            continue
        if _looks_numeric(s) >= 0.8:
            pct = s.astype(str).str.contains("%", na=False).any()
            out[c] = pd.to_numeric(s.astype(str).str.replace(r"[₹$€£,%\s]", "", regex=True),
                                   errors="coerce")
            log.append(f"{c}: converted text to numbers (removed ₹/$/commas{'/%' if pct else ''})")
            code.append(f"df['{c}'] = pd.to_numeric(df['{c}'].astype(str).str.replace(r'[₹$€£,%\\s]', '', regex=True), errors='coerce')")
            continue
        if _looks_date(s) >= 0.8:
            out[c] = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
            log.append(f"{c}: converted mixed date formats to one date type")
            code.append(f"df['{c}'] = pd.to_datetime(df['{c}'], errors='coerce', dayfirst=True, format='mixed')")
            continue
        trimmed = s.where(s.isna(), s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True))
        variants = _case_variants(trimmed)
        if variants:
            # map each variant to its most common spelling
            counts = trimmed.value_counts()
            mapping = {}
            for g in variants.values():
                best = max(g, key=lambda x: counts.get(x, 0))
                best = best.strip().title() if best.islower() or best.isupper() else best.strip()
                mapping.update({v: best for v in g})
            canon = {re.sub(r"\s+", " ", k.strip().lower()): v for k, v in mapping.items()}
            trimmed = trimmed.map(
                lambda x: canon.get(re.sub(r"\s+", " ", str(x).strip().lower()), x)
                if pd.notna(x) else x)
            log.append(f"{c}: merged {len(mapping)} spellings into {len(set(mapping.values()))} labels")
            code.append(f"df['{c}'] = df['{c}'].str.strip().replace({mapping!r})")
        elif (trimmed != s).any():
            log.append(f"{c}: trimmed extra spaces")
            code.append(f"df['{c}'] = df['{c}'].str.strip()")
        out[c] = trimmed

    # 3. duplicates
    if drop_dups:
        n = int(out.duplicated().sum())
        if n:
            out = out.drop_duplicates().reset_index(drop=True)
            log.append(f"Dropped {n} rows that became duplicates after cleaning")
            code.append("df = df.drop_duplicates()")

    # 4. outliers
    if cap_outliers:
        for c in out.select_dtypes("number").columns:
            q1, q3 = out[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
                n = int(((out[c] < lo) | (out[c] > hi)).sum())
                if n:
                    out[c] = out[c].clip(lo, hi)
                    log.append(f"{c}: capped {n} extreme outliers to [{lo:,.1f}, {hi:,.1f}]")
                    code.append(f"df['{c}'] = df['{c}'].clip({lo:.4f}, {hi:.4f})")

    # 5. missing values
    if fill_missing:
        for c in out.columns:
            n = int(out[c].isna().sum())
            if not n:
                continue
            if pd.api.types.is_numeric_dtype(out[c]):
                v = out[c].median()
                out[c] = out[c].fillna(v)
                log.append(f"{c}: filled {n} blanks with median {v:,.2f}")
                code.append(f"df['{c}'] = df['{c}'].fillna(df['{c}'].median())")
            elif pd.api.types.is_datetime64_any_dtype(out[c]):
                log.append(f"{c}: left {n} unparseable/blank dates empty (not guessed)")
            else:
                mode = out[c].mode()
                if not mode.empty:
                    out[c] = out[c].fillna(mode.iloc[0])
                    log.append(f"{c}: filled {n} blanks with most common value '{mode.iloc[0]}'")
                    code.append(f"df['{c}'] = df['{c}'].fillna(df['{c}'].mode()[0])")

    return out, log, code
