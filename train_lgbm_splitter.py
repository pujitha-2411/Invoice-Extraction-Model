import re
import json
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from step2_lgbm_splitter import group_tokens_into_lines, extract_line_features

OCR_FOLDER = Path(r"C:\Users\Administrator\Desktop\invoice_ml\ocr_outputs")
MODEL_OUT = Path(r"C:\Users\Administrator\Desktop\invoice_ml\lgbm_splitter.txt")

INV_START_RE = re.compile(r"\b(commercial\s*invoice|tax\s*invoice|proforma\s*invoice|invoice\s*no|发票|商业发票)\b", re.I)
PACKING_LIST_RE = re.compile(r"\b(packing\s*list|detailed\s*packing|装箱单)\b", re.I)

def build_training_dataset() -> pd.DataFrame:
    all_rows = []
    for ocr_file in OCR_FOLDER.glob("*_ocr.json"):
        pages = json.loads(ocr_file.read_text(encoding="utf-8"))
        for page in pages:
            lines = group_tokens_into_lines(page["tokens"])
            if not lines:
                continue
            df = extract_line_features(lines)
            
            labels = []
            for idx, line in enumerate(lines):
                line_text = " ".join(t["text"] for t in line)
                is_inv_header = bool(INV_START_RE.search(line_text))
                is_pl_header = bool(PACKING_LIST_RE.search(line_text))
                
                # Label = 1 if a new Commercial Invoice starts on this line (top of page OR mid-page after a large vertical gap)
                if is_inv_header and not is_pl_header and (idx <= 3 or df.loc[idx, "vertical_gap_above"] > 35):
                    labels.append(1)
                else:
                    labels.append(0)
            
            df["target_split"] = labels
            df["doc_name"] = ocr_file.stem
            all_rows.append(df)

    return pd.concat(all_rows, ignore_index=True)

def train_splitter():
    df = build_training_dataset()
    feature_cols = [
        "y0_norm", "line_height", "line_width",
        "vertical_gap_above", "has_header_kw", "has_footer_kw", "token_count"
    ]
    X = df[feature_cols]
    y = df["target_split"]

    print(f"Total lines across 38 files: {len(df)} | Positive invoice-start boundaries: {y.sum()}")

    train_data = lgb.Dataset(X, label=y)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    model = lgb.train(params, train_data, num_boost_round=120)
    model.save_model(str(MODEL_OUT))
    print(f"Saved trained LightGBM splitter to {MODEL_OUT}")

if __name__ == "__main__":
    train_splitter()
