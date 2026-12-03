# Multimodal LayoutLMv3 Customs Invoice Extraction ? Evaluation Report

## 1. End-to-End Pipeline Benchmark (CPU)
- **Total Pdfs Processed:** 38
- **Total Invoices Extracted:** 106
- **Valid Invoices:** 91
- **Validation Errors:** 15
- **Pass Rate Pct:** 85.85

## 2. LayoutLMv3 Token-Classification Training Metrics
- **Compute Device:** CPU (8 threads)
- **Final Training Loss:** 0.513
- **Validation Token Accuracy:** 0.9517
- **Validation Precision (micro):** 0.1429
- **Validation Recall (micro):** 0.0833
- **Validation F1-Score (micro):** 0.1053

### Per-Field Validation Breakdown (seqeval)
`	ext
                   precision    recall  f1-score   support

   CONSIGNEE_NAME     0.0000    0.0000    0.0000         6
   CONSIGNOR_NAME     0.1429    1.0000    0.2500         3
COUNTRY_OF_ORIGIN     0.0000    0.0000    0.0000         3
         CURRENCY     0.0000    0.0000    0.0000         4
     INVOICE_DATE     0.0000    0.0000    0.0000         7
   INVOICE_NUMBER     0.0000    0.0000    0.0000         7
    INVOICE_VALUE     0.0000    0.0000    0.0000         4
   PACKAGES_COUNT     0.0000    0.0000    0.0000         1
        PO_NUMBER     0.0000    0.0000    0.0000         1

        micro avg     0.1429    0.0833    0.1053        36
        macro avg     0.0159    0.1111    0.0278        36
     weighted avg     0.0119    0.0833    0.0208        36

`
