import cgi, json, tempfile, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from predict_invoice_json import predict_pdf_to_json

HTML = """<!doctype html><html><head><title>Invoice JSON Extractor</title>
<style>body{font-family:Segoe UI,sans-serif;max-width:900px;margin:30px auto;padding:0 16px;background:#f7f9fc}
.box{background:#fff;padding:24px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,.08)}
button{background:#0b57d0;color:#fff;border:0;padding:10px 20px;border-radius:6px;cursor:pointer;font-size:15px}
pre{background:#111827;color:#e5e7eb;padding:16px;border-radius:8px;overflow-x:auto;font-size:13px}</style></head>
<body><div class="box"><h2>Commercial Invoice PDF Upload &amp; JSON Extractor</h2>
<form method="post" enctype="multipart/form-data">
<input type="file" name="pdf_file" accept=".pdf" required />
<button type="submit">Extract JSON</button></form>__RESULT__</div></body></html>"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML.replace("__RESULT__", "").encode("utf-8"))

    def do_POST(self):
        form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={"REQUEST_METHOD": "POST"})
        item = form["pdf_file"]
        tmp = Path(tempfile.gettempdir()) / Path(item.filename).name
        tmp.write_bytes(item.file.read())
        res = predict_pdf_to_json(str(tmp))
        pretty = json.dumps(res, indent=2, ensure_ascii=False)
        block = f"<h3>Result: {Path(item.filename).name}</h3><pre>{pretty}</pre>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML.replace("__RESULT__", block).encode("utf-8"))

if __name__ == "__main__":
    url = "http://127.0.0.1:8080"
    print(f"Upload UI running at {url} (Press Ctrl+C to stop)")
    webbrowser.open(url)
    HTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
