"""Convert a '# %%' percent-format script into a Jupyter notebook.
usage: python tools/py_to_ipynb.py notebook/waitlist_fund_model.py notebook/waitlist_fund_model.ipynb
"""
import sys, re
import nbformat

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
cells = []
for block in re.split(r"^# %%", text, flags=re.M):
    if not block.strip():
        continue
    if block.startswith(" [markdown]"):
        body = block.split("\n", 1)[1] if "\n" in block else ""
        md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(md))
    else:
        cells.append(nbformat.v4.new_code_cell(block.split("\n", 1)[1].strip() if "\n" in block else ""))
nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbformat.write(nb, dst)
print(f"wrote {dst} ({len(cells)} cells)")
