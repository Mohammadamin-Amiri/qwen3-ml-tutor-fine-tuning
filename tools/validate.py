"""Offline release checks. Run from the repository root with Python and Git."""
import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4
from shutil import rmtree

try:
    from packaging.requirements import Requirement
except ImportError:
    from pip._vendor.packaging.requirements import Requirement


def check(ok, label):
    if not ok:
        raise SystemExit("FAIL " + label)


root = Path(__file__).resolve().parents[1]
check(Path.cwd() == root, "Run from the repository root")
notebook = "notebooks/qwen3_ml_tutor.ipynb"
public = {notebook, "README.md", "data/README.md", "docs/THIRD_PARTY_NOTICES.md",
          ".gitignore", "requirements.txt", "tools/validate.py"}
check(all(Path(name).is_file() for name in public), "release files")
nb = json.loads(Path(notebook).read_text(encoding="utf-8"))
check(set(nb) == {"nbformat", "nbformat_minor", "metadata", "cells"}
      and (nb["nbformat"], nb["nbformat_minor"]) == (4, 5)
      and nb["metadata"] == {"kernelspec": {"name": "python3", "language": "python",
                                           "display_name": "Python 3"}}
      and isinstance(nb["cells"], list) and nb["cells"], "notebook header")
ids, imports, code = set(), set(), []
for cell in nb["cells"]:
    kind = cell["cell_type"]
    fields = {"cell_type", "metadata", "id", "source"}
    check(kind in ("markdown", "code") and cell["metadata"] == {}, "cell metadata")
    check(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cell["id"]) and cell["id"] not in ids,
          "cell identifier")
    ids.add(cell["id"])
    check(isinstance(cell["source"], list) and all(isinstance(s, str) for s in cell["source"]),
          "cell source")
    if kind == "code":
        fields.update(["outputs", "execution_count"])
        check(cell["outputs"] == [] and cell["execution_count"] is None, "saved state")
        tree = ast.parse("".join(cell["source"]))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module.split(".")[0])
        code.append(compile(tree, cell["id"], "exec"))
    check(set(cell) == fields, "unexpected cell fields")

try:
    import nbformat
except ImportError:
    print("SKIP optional nbformat validator (strict v4.5 subset checked)")
else:
    nbformat.validate(nb)
    print("PASS nbformat schema")
print("PASS notebook structure, clean outputs and syntax", len(ids), "cells")
requirements = [Requirement(s) for s in Path("requirements.txt").read_text().splitlines()
                if s.strip() and not s.startswith("#")]
declared = {r.name for r in requirements}
check(len(requirements) == len(declared) and
      (imports - sys.stdlib_module_names) | {"accelerate", "safetensors", "nbformat",
                                           "jupyterlab", "ipykernel"} <= declared,
      "dependency coverage")
print("PASS dependency syntax and import coverage", len(declared), "requirements")

sensitive = re.compile(
    r"hf_[a-zA-Z0-9]{16,}|(?:ghp_|sk-|AIza)[\w-]{18,}|AKIA[A-Z0-9]{16}|"
    r"BEGIN [A-Z ]*PRIVATE KEY|[\w.+-]+@[\w.-]+\.\w+|gradio\.live|"
    r"executionInfo|authorship_tag|userId|/content/|google\.colab|"
    r"(?:password|api_key|access_token)\s*=\s*['\"]\S+", re.I)
for name in public - {"tools/validate.py"}:
    check(not sensitive.search(Path(name).read_text(encoding="utf-8")), "privacy " + name)
print("PASS common secret, identity and hosted-session patterns")

folder = root / (".validate-" + uuid4().hex)
folder.mkdir()
tmp = str(folder)
try:
    sample = folder / "test.json"
    example = json.loads(Path("data/README.md").read_text(encoding="utf-8")
                         .split("```json")[-1].split("```")[0])
    state = {}
    for block in code:
        exec(block, state)
    check(state["MODE"] == "inspect" and "model" not in state, "inspect mode")
    sample.write_text(json.dumps(example * 2), encoding="utf-8")
    check(len(state["read_records"](sample)) == 2, "valid input")
    for bad in ([], example, [None, None], [{"messages": []}] * 2):
        sample.write_text(json.dumps(bad), encoding="utf-8")
        try:
            state["read_records"](sample)
        except ValueError:
            continue
        raise SystemExit("FAIL malformed input accepted")
    print("PASS inspect execution and input checks")

    # Use an isolated temporary Git index without touching the project repository.
    subprocess.run(["git", "init", "-q", tmp], check=True)
    (folder / ".gitignore").write_bytes(Path(".gitignore").read_bytes())
    private = {"data/private.json", "ml_tutor_dataset.json", "adapter/README.md",
               "outputs/run-01/config.json", "checkpoint-10/state.json",
               "models/config.json", "model.safetensors", "pytorch_model.bin",
               "adapter_config.json", "tokenizer.json", "chat_template.jinja",
               ".env", "private.key", "weights.pt", "x.gguf", "x.onnx",
               ".ipynb_checkpoints/work.ipynb", "qwen3_ml_tutor_lora/README.md"}
    result = subprocess.run(["git", "-C", tmp, "-c", "core.excludesFile=/dev/null",
                             "check-ignore", "--no-index", *sorted(private | public)],
                            capture_output=True, text=True, check=True)
    check(set(result.stdout.splitlines()) == private, "Git exclusions")
    print("PASS Git exclusions", len(private), "private and", len(public), "public paths")
finally:
    if folder.resolve().parent == root and folder.name.startswith(".validate-"):
        rmtree(folder)
