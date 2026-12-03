import re
from pathlib import Path

p = Path("_regex_fallback.py")
text = p.read_text(encoding="utf-8")

# 1. Restore strict no-space code group (fixes "11206977 Grampanchayat House" & INV 5 2 over-splitting)
text = text.replace(
    r"((?=[A-Za-z0-9/\s-]*\d)[A-Za-z0-9][-A-Za-z0-9/\s]{3,28})",
    r"((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{3,24})",
)

# 2. Add dedicated pattern for spaced hyphen invoice numbers like "OSC - E26001438"
old_inv_list = '"invoice_number": ['
new_inv_list = '''"invoice_number": [
        r"(?:invoice|inv)[.\\s]*(?:no|number|#)[.:;]?\\s*([A-Z]{2,5}\\s*-\\s*[A-Z0-9]{4,14})",'''
if "OSC" not in text and "[A-Z]{2,5}\\s*-\\s*[A-Z0-9]" not in text:
    text = text.replace(old_inv_list, new_inv_list, 1)

# 3. Fix top_corp to match "Co.Ltd" (dot with no space) for INV (17).pdf
text = text.replace(
    r"(?:Co\.?,?\s*Ltd\.?|Pvt\.?\s*Ltd\.?|Ltd\.?|Inc\.?|GmbH|Corp\.?|LLC|S\.A\.|B\.V\.)",
    r"(?:Co\.?,?\s*Ltd\.?|Pvt\.?\s*Ltd\.?|Ltd\.?|Inc\.?|GmbH|Corp\.?|LLC|S\.A\.|B\.V\.)",
)
# Ensure top_corp allows parentheses like "(China) Co.Ltd"
text = text.replace(
    r"r\"\b([A-Z][A-Za-z0-9&.,-]+\s+[A-Za-z0-9&.,\s-]{2,55}?",
    r"r\"\b([A-Z][A-Za-z0-9&.,()-]+\s+[A-Za-z0-9&.,()\s-]{2,65}?",
)

# 4. Make OTIS Elevator Company (India) Ltd match cleanly on BST26
text = text.replace(
    r"r\"\b(OTIS\s+ELEVATOR(?:\s+CO(?:MPANY)?\.?(?:\s*\(INDIA\))?(?:\s+LTD\.?)?)?)\"",
    r"r\"\b(OTIS\s+Elevator(?:\s+Company|\s+Co\.?)?(?:\s*\(India\))?(?:\s+Ltd\.?)?)\"",
)

p.write_text(text, encoding="utf-8")
print("Saved clean _regex_fallback.py")
