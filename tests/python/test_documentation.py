"""Executable public guides and the Python interface they describe."""
import ast
from functools import lru_cache
import inspect
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import warnings

import pytest

import disper26 as d26
from examples import cowling_rayleigh, gravity_phase_correction


ROOT = Path(__file__).resolve().parents[2]
GUIDES = ["README.md", "examples/README.md", "example_jp/README.md"] + [
    f"{folder}/{guide}_api.md"
    for folder in ("docs", "docs_jp") for guide in ("public", "lowlevel")
]
LINK_GUIDES = GUIDES + ["docs/install.md", "docs/mode_counting.md", "docs/fluid_layers.md"] + [
    f"{folder}/{name}.md" for folder in ("docs", "docs_jp")
    for name in ("naming_convention", "sensitivity_implementation_map")
]


@pytest.mark.parametrize("guide", GUIDES)
def test_python_blocks_in_reading_order(guide, tmp_path, monkeypatch):
    # Run only the selected repository guides. Blocks in a guide share inputs.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    text = (ROOT / guide).read_text(encoding="utf-8")
    blocks = list(re.finditer(r"^```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL))
    assert blocks and len(blocks) == text.count("```python")
    namespace = {}
    for block in blocks:
        line = text.count("\n", 0, block.start(1))
        code = block.group(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", d26.ConvergenceWarning)
            # These two GRID calls can reach the default refinement limit.
            if guide.endswith("/public_api.md") and re.search(
                    r"compute_dispersion_curve\(\s*grid,\s*periods=", code):
                warnings.filterwarnings("ignore", "Refinement limit reached before requested tolerance",
                                        d26.ConvergenceWarning)
            exec(compile("\n" * line + code, guide, "exec"), namespace)


@lru_cache(None)
def anchors(path):
    """Explicit anchors and the simple Markdown headings used by these guides."""
    text = path.read_text(encoding="utf-8")
    names = set(re.findall(r'<a (?:id|name)="([^"]+)"', text))
    for heading in re.findall(r"^#+ (.+)", text, re.MULTILINE):
        label = re.sub(r"\[(.*?)\]\([^)]+\)", r"\1", heading)
        names.add(re.sub(r"[^\w -]", "", label.lower()).replace(" ", "-"))
    return names


@pytest.mark.parametrize("guide", LINK_GUIDES)
def test_local_links_and_images(guide):
    path = ROOT / guide
    text = path.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'<img src="([^"]+)"', text)
    for link in links:
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        target = path.parent / unquote(url.path) if url.path else path
        assert target.exists(), link
        if url.fragment and target.suffix == ".md":
            assert unquote(url.fragment) in anchors(target), link


def test_gravity_tables_match_printed_precision():
    correction, _ = gravity_phase_correction.run()
    direct = cowling_rayleigh.run()["sea", "all"]
    reference = correction.phase_velocity
    speeds = [reference, reference + correction.delta_c, direct.phase_velocity]
    direct_shift = direct.phase_velocity - reference
    relative_difference = abs((correction.delta_c - direct_shift) / direct_shift)
    for guide in ("examples/README.md", "example_jp/README.md"):
        text = (ROOT / guide).read_text(encoding="utf-8")
        section = text.split('id="gravity-examples"')[1].split('id="bed-warning"')[0]
        values = re.findall(r"^\|[^|]+\| (\d+\.\d+) \|$", section, re.MULTILINE)
        assert values == [f"{speed:.6f}" for speed in speeds], guide
        for shift in (correction.delta_c, direct_shift):
            assert f"{shift:.6f} km/s" in section.replace("−", "-"), guide
        assert f"{relative_difference:.0%}" in section, guide


def test_public_names_and_dispersion_signatures():
    stub = Path(d26.__file__).with_suffix(".pyi")
    declarations = {n.name: n for n in ast.parse(stub.read_text(encoding="utf-8")).body
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    assert set(d26.__all__) == declarations.keys()
    for name in declarations:
        assert hasattr(d26, name)
    for name in ("compute_dispersion", "compute_dispersion_curve",
                 "compute_gravity_phase_correction", "compute_dispersion_cowling_rayleigh"):
        args = declarations[name].args
        runtime = inspect.signature(getattr(d26, name)).parameters
        assert list(runtime) == [a.arg for a in args.args + args.kwonlyargs]
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            param = runtime[arg.arg]
            assert param.kind == inspect.Parameter.KEYWORD_ONLY
            assert (param.default is inspect.Parameter.empty) == (default is None)
    options = d26.Options()
    assert (options.method, options.start, options.strict) == ("standard", "long", False)
    assert options.verify is options.verify_mode is options.c_range is options.on_violation is None
    for name in ("compute_gravity_phase_correction", "compute_dispersion_cowling_rayleigh"):
        params = inspect.signature(getattr(d26, name)).parameters
        assert params["region"].default == "solid"
        assert params["gravity"].default == 9.80665e-3
    for name in ("warning_reason", "bed_residual_ppm", "root_bracket_width"):
        assert getattr(d26.ModeSolution, name).__doc__
