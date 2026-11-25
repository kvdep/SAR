import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
p = os.path.join(SCRIPT_DIR, "..", "html", "index.html")

p_data = os.path.join(SCRIPT_DIR, "..", "html", "data.js")
p_vendor = os.path.join(SCRIPT_DIR, "..", "html", "vendor")

if os.path.exists(p):
    mtime = os.path.getmtime(p)
    print(f"index.html size: {os.path.getsize(p) / 1024:.1f} KB")
    print(f"Last modified: {time.ctime(mtime)}")

    with open(p, "r", encoding="utf-8") as f:
        full = f.read()

    print("mode-tab-gis in full:", "mode-tab-gis" in full)
    print("mode-tab-bench in full:", "mode-tab-bench" in full)
    print("data.js script link in full:", 'src="data.js"' in full)
    print("leaflet vendor link in full:", 'vendor/leaflet.js' in full)
    print("katex vendor link in full:", 'vendor/katex.min.js' in full)
    print("marked vendor link in full:", 'vendor/marked.min.js' in full)
else:
    print(f"File not found: {p}")

if os.path.exists(p_data):
    print(f"data.js size: {os.path.getsize(p_data) / 1024 / 1024:.2f} MB")
else:
    print(f"data.js not found: {p_data}")

for vf in ["leaflet.js", "leaflet.css", "katex.min.js", "katex.min.css", "auto-render.min.js", "marked.min.js"]:
    vfp = os.path.join(p_vendor, vf)
    print(f"Vendor file {vf:20s}: {'OK (' + str(os.path.getsize(vfp)) + ' B)' if os.path.exists(vfp) else 'MISSING'}")

print("\nAll HTML files in SAR root directory (must be empty of duplicate bundles):")
for f in os.listdir(PROJECT_ROOT):
    if f.endswith(".html"):
        fp = os.path.join(PROJECT_ROOT, f)
        print(f"  {f:40s} | {os.path.getsize(fp)/1024/1024:.2f} MB | {time.ctime(os.path.getmtime(fp))}")
