"""Compatibility of the feature imports with the original Python extension."""

import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import disper26py as raw
import disper26.lowlevel as ll
from disper26.lowlevel import compliance, psv, sh


@pytest.mark.parametrize("first", [
    "disper26", "disper26py", "disper26.lowlevel", "disper26.lowlevel.psv",
    "disper26.lowlevel.sh", "disper26.lowlevel.compliance",
])
def test_import_order(first):
    # Exercise the real import machinery without any earlier pytest imports.
    script = f"""
import sys
import warnings
sys.path[:] = sys.argv[1:]
warnings.filterwarnings("error", module=r"^(disper26(py)?([.]|$)|__main__$)")
import {first}
if '{first}' in ('disper26', 'disper26py'):
    assert 'disper26.lowlevel' not in sys.modules
import disper26 as api
import disper26.lowlevel as ll
import disper26py as raw
for feature in ('psv', 'sh', 'compliance'):
    name = 'disper26.lowlevel.' + feature
    assert (name in sys.modules) == (name == '{first}')
assert 'lowlevel' not in api.__all__
assert ll.PhysicalParameters is raw.PhysicalParameters
assert ll.PhysicalParameters is not api.Material
from disper26.lowlevel import compliance
from disper26py.compliance import compute_kernels_variational_layer_cake
assert compliance.compute_kernels_variational_layer_cake is compute_kernels_variational_layer_cake
"""
    subprocess.run([sys.executable, "-c", script, *sys.path], check=True)


def _check_arguments(function, declaration):
    # pybind11 publishes its signature on the first line of the docstring.
    # Unnamed C++ arguments appear as arg0, arg1, ... and are positional only.
    signature = function.__doc__.splitlines()[0]
    bound = ast.parse(f"def {signature}: ...").body[0].args
    stub = declaration.args
    assert bound.vararg is stub.vararg is None
    assert bound.kwarg is stub.kwarg is None
    positional = [f"arg{i}" for i in range(len(stub.posonlyargs))]
    assert [a.arg for a in bound.posonlyargs + bound.args] == positional + [a.arg for a in stub.args]
    assert [a.arg for a in bound.kwonlyargs] == [a.arg for a in stub.kwonlyargs]
    assert len(bound.defaults) == len(stub.defaults)
    for actual, expected in zip(bound.defaults + bound.kw_defaults, stub.defaults + stub.kw_defaults):
        # None in the AST marks a required keyword. A literal None is a default.
        assert (actual is None) == (expected is None)
        if expected is not None and ast.literal_eval(expected) is not Ellipsis:
            assert ast.literal_eval(actual) == ast.literal_eval(expected)


@pytest.mark.parametrize("module, source, names", [
    (ll, raw, {
        "PhysicalParameters", "create_isotropic_parameters", "create_fluid_parameters",
        "create_vti_layer_from_depth", "search_roots", "compute_mode_count",
        "compute_group_velocity_ad", "compute_hv_ratio",
    }),
    (compliance, raw.compliance, {"compute_kernels_variational_layer_cake"}),
    (psv, raw, {"compute_layer_matrix_p_sv", "compute_eigenfunctions_rayleigh"}),
    (sh, raw, {"compute_layer_matrix_sh", "compute_eigenfunctions_love"}),
])
def test_feature_exports_and_stubs(module, source, names):
    assert set(module.__all__) == names
    for name in names:
        assert getattr(module, name) is getattr(source, name)
    stub = ast.parse(Path(module.__file__).with_suffix(".pyi").read_text(encoding="utf-8"))
    exports, = [node.value for node in stub.body if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "__all__"]
    assert ast.literal_eval(exports) == module.__all__
    assert {node.name for node in stub.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and not node.name.startswith("_")} == names
    for node in stub.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            _check_arguments(getattr(module, node.name), node)


def test_shared_parameters_and_arguments():
    fluid = ll.create_fluid_parameters(vp=1.5, rho=1.03)
    assert (fluid.gravity, fluid.gravity_internal_scale, fluid.gravity_surface_scale) == (0., 1., 0.)
    layer, thickness = raw.create_vti_layer_from_depth(20., 20., 8., 6., 6., 2.5, 5., 15.)
    assert isinstance(layer, ll.PhysicalParameters)
    assert thickness == 10.
    with pytest.raises(TypeError):
        ll.search_roots([], [], layer, 1., 1., 2., 50, wave_type="Rayleigh")


@pytest.mark.parametrize("wave", ["Rayleigh", "Love"])
def test_layer_calculations_with_mixed_imports(wave):
    layer = ll.create_isotropic_parameters(vs=3.2, vp=5.8, rho=2.6)
    half_space = raw.create_isotropic_parameters(4.5, 8., 3.3)
    omega = 2 * np.pi / 5.
    stack = ([layer], [15.], half_space, omega)
    lower = 2. if wave == "Rayleigh" else 3.2
    roots = ll.search_roots(*stack, lower, 4.4, 200, wave)
    assert roots and roots == raw.search_roots(*stack, lower, 4.4, 200, wave)
    assert ll.search_roots([layer], np.array([15.]), half_space, omega, lower, 4.4, 200, wave) == roots
    c = roots[0]
    # Use the same count window as the low-level guide for this two-layer model.
    assert [ll.compute_mode_count(*stack, c * (1 + delta), wave_type=wave)
            for delta in (-3e-4, 3e-4)] == [0, 1]
    assert ll.compute_group_velocity_ad(*stack, c, wave) == raw.compute_group_velocity_ad(*stack, c, wave)
    hv = ll.compute_hv_ratio(*stack, c, wave)
    if wave == "Rayleigh":
        assert hv == raw.compute_hv_ratio(*stack, c, wave)
        propagate = psv.compute_layer_matrix_p_sv
        components = ("uz", "szz", "ur", "szr")
        matrix = propagate(layer, 15., omega, c)
        assert matrix.shape == (4, 4)
        np.testing.assert_array_equal(matrix, raw.compute_layer_matrix_p_sv(layer, 15., omega, c))
        fields = psv.compute_eigenfunctions_rayleigh(*stack, c, 10)
        expected = raw.compute_eigenfunctions_rayleigh(*stack, c, 10)
    else:
        assert np.isnan(hv)
        propagate = sh.compute_layer_matrix_sh
        components = ("uy", "tyz")
        matrix = propagate(layer, 15., omega, c)
        assert matrix.shape == (2, 2)
        np.testing.assert_array_equal(matrix, raw.compute_layer_matrix_sh(layer, 15., omega, c))
        fields = sh.compute_eigenfunctions_love(*stack, c, 10)
        expected = raw.compute_eigenfunctions_love(*stack, c, 10)
    assert matrix.dtype == np.complex128
    dtypes = {name: np.complex128 for name in components}
    dtypes["depth"] = np.float64
    if wave == "Rayleigh":
        dtypes["is_fluid"] = np.bool_
    assert fields.keys() == expected.keys() == dtypes.keys()
    for name, dtype in dtypes.items():
        assert fields[name].dtype == dtype
        np.testing.assert_array_equal(fields[name], expected[name])

    # Depth increases downward, while the layer matrices use z positive upward.
    # Match test_signed_layer_matrix_and_legacy_depth_utilities for this short step.
    assert fields["depth"][0] == 0. < fields["depth"][1] < stack[1][0]
    dz = fields["depth"][0] - fields["depth"][1]
    states = np.stack([fields[name] for name in components])
    np.testing.assert_allclose(propagate(layer, dz, omega, c) @ states[:, 0],
                               states[:, 1], rtol=1e-12, atol=1e-12)
