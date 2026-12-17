"""Import functions from another notebook.

    hamilton_filter_K, regime_params = import_from("4_4_model4_hamilton", "hamilton_filter_K", "regime_params")

"""
import ast
import json
import types

from .config import ROOT

NOTEBOOKS = ROOT / "notebooks"
TAG = "# export"
_loaded = {}


def _is_import(node):
    """An import statement, or an assignment from import_from(...)."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    return (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "import_from")


def load_notebook(name):
    """The definitions of notebooks/<name>.ipynb as a module (cached)."""
    if name in _loaded:
        return _loaded[name]
    path = NOTEBOOKS / f"{name}.ipynb"
    cells = [("".join(c["source"])) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    module = types.ModuleType(f"notebook_{name}", f"The # export cells of notebooks/{name}.ipynb")
    module.import_from = import_from
    # first the imports of every code cell, then the # export cells in notebook order
    imports = []
    for source in cells:
        try:
            tree = ast.parse(source)
        except SyntaxError:          # cells with IPython magics
            continue
        imports += [node for node in tree.body if _is_import(node)]
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(path), "exec"), module.__dict__)
    for source in cells:
        if source.startswith(TAG):
            exec(compile(source, str(path), "exec"), module.__dict__)
    _loaded[name] = module
    return module


def import_from(name, *names):
    """The objects `names` defined in notebooks/<name>.ipynb: one object for one name, else a tuple."""
    module = load_notebook(name)
    missing = [n for n in names if not hasattr(module, n)]
    if missing:
        raise ImportError(f"{', '.join(missing)} not defined in a '{TAG}' cell of notebooks/{name}.ipynb")
    objects = tuple(getattr(module, n) for n in names)
    return objects[0] if len(objects) == 1 else objects
