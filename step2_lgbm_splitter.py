import re
import pandas as pd
import lightgbm as lgb

HEADER_KEYWORDS = re.compile(r"(commercial\s*invoice|tax\s*invoice|proforma\s*invoice|发票|商业发票)", re.I)
FOOTER_KEYWORDS = re.compile(r"(total\s*amount|grand\s*total|amount\s*due|合计|总计)", re.I)


def group_tokens_into_lines(tokens: list, y_tolerance: int = 8) -> list:
    if not tokens:
        return []
    # Sort strictly top-to-bottom (y0), then left-to-right (x0)
    sorted_tokens = sorted(tokens, key=lambda t: (t["box"][1], t["box"][0]))
    lines = []
    current_line = [sorted_tokens[0]]

    for tok in sorted_tokens[1:]:
        if abs(tok["box"][1] - current_line[-1]["box"][1]) <= y_tolerance:
            current_line.append(tok)
        else:
            lines.append(sorted(current_line, key=lambda t: t["box"][0]))
            current_line = [tok]
    lines.append(sorted(current_line, key=lambda t: t["box"][0]))
    return lines


def extract_line_features(lines: list) -> pd.DataFrame:
    rows = []
    prev_y1 = 0
    for idx, line in enumerate(lines):
        text = " ".join(t["text"] for t in line)
        x0 = min(t["box"][0] for t in line)
        y0 = min(t["box"][1] for t in line)
        x1 = max(t["box"][2] for t in line)
        y1 = max(t["box"][3] for t in line)
        vertical_gap = max(0, y0 - prev_y1)
        prev_y1 = y1

        rows.append({
            "line_idx": idx,
            "y0_norm": y0,
            "line_height": y1 - y0,
            "line_width": x1 - x0,
            "vertical_gap_above": vertical_gap,
            "has_header_kw": int(bool(HEADER_KEYWORDS.search(text))),
            "has_footer_kw": int(bool(FOOTER_KEYWORDS.search(text))),
            "token_count": len(line),
        })
    return pd.DataFrame(rows)


def split_invoices_on_page(tokens: list, model_path: str = "lgbm_splitter.txt") -> list:
    lines = group_tokens_into_lines(tokens)
    if not lines:
        return []

    df_features = extract_line_features(lines)
    feature_cols = [
        "y0_norm", "line_height", "line_width",
        "vertical_gap_above", "has_header_kw", "has_footer_kw", "token_count"
    ]

    try:
        booster = lgb.Booster(model_file=model_path)
        preds = booster.predict(df_features[feature_cols])
        # Require BOTH high LightGBM probability (> 0.85) AND a true multi-invoice vertical gap (> 75)
        split_indices = [
            i for i, p in enumerate(preds)
            if p > 0.85 and i > 4 and df_features.loc[i, "vertical_gap_above"] > 75
        ]
    except Exception:
        split_indices = [
            i for i, row in df_features.iterrows()
            if i > 4 and row["has_header_kw"] == 1 and row["vertical_gap_above"] > 75
        ]

    invoice_chunks = []
    start_idx = 0
    for split_idx in split_indices + [len(lines)]:
        chunk_tokens = [tok for line in lines[start_idx:split_idx] for tok in line]
        if chunk_tokens:
            invoice_chunks.append(chunk_tokens)
        start_idx = split_idx

    return invoice_chunks
