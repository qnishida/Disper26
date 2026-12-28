"""Guard source boundaries beyond the isolated CMake executables.

Check single-line literal includes even in inactive preprocessor branches.
Quoted includes must resolve within the project. The isolated builds
separately exercise the compiler's actual include resolution.
"""
import re
from pathlib import Path


SRC = (Path(__file__).resolve().parents[2] / "src").resolve()
INCLUDE = re.compile(r'^\s*#\s*include\s*(["<])([^">]+)[">]', re.MULTILINE)


def project_includes():
    files = {p.resolve(): p.relative_to(SRC).as_posix() for p in SRC.rglob("*")
             if p.suffix in {".h", ".hpp", ".cpp", ".inc", ".inl", ".ipp", ".tpp"}}
    # src/CMakeLists.txt generates these forwarding headers in the build tree.
    aliases = {f"disper26/{name}": name for name in ("api.hpp", "api_c.h", "disper26_c.h")}
    graph = {}
    for path, name in files.items():
        graph[name] = set()
        for opening, include in INCLUDE.findall(path.read_text(encoding="utf-8")):
            if include in aliases:
                graph[name].add(aliases[include])
                continue
            bases = (path.parent, SRC, SRC.parent) if opening == '"' else (SRC, SRC.parent)
            for base in bases:
                target = files.get((base / include).resolve())
                if target is not None:
                    graph[name].add(target)
                    break
            else:
                assert opening == "<", f"Unresolved include from {name} to {include}"
    return graph


def test_solver_dependencies():
    graph = project_includes()

    # Fail if a move leaves a rule pointing at a missing file or empty directory.
    def targets(rules):
        result = set()
        for rule in rules:
            if rule.endswith("/"):
                group = {name for name in graph if name.startswith(rule)}
                assert group, rule
                result.update(group)
            else:
                assert rule in graph, rule
                result.add(rule)
        return result

    # Every path from production into validation must cross this boundary.
    validation = targets(("validation/",))
    for name, includes in graph.items():
        if name not in validation:
            for target in includes:
                assert target not in validation, f"{name} -> {target}"

    def check(entry, rules, required=(), stop_at=()):
        forbidden = targets(rules)
        pending = [(entry,)]
        seen = set()
        while pending:
            chain = pending.pop()
            name = chain[-1]
            if name in seen:
                continue
            seen.add(name)
            if name in stop_at:
                continue
            for target in graph[name]:
                assert target not in forbidden, " -> ".join((*chain, target))
                pending.append((*chain, target))
        for target in required:
            assert target in seen, f"Missing dependency from {entry} to {target}"

    adapter = "cowling_rayleigh.hpp"
    rayleigh = "psv/coupled/cowling_rayleigh_local.hpp"
    external = "psv/coupled/cowling_external_local.hpp"
    direct = (adapter, rayleigh, external, "psv/coupled/cowling_refine.hpp")
    lookup = ("dispersion_interface.hpp", "disper26.cpp", "dispersion_tracking.hpp",
              "dispersion_context.hpp", "psv/mode_count.hpp", "sh/mode_count.hpp",
              "psv/coupled/ocean_count.hpp", "psv/coupled/external_gravity.hpp")
    common = "psv/coupled/cowling_common.hpp"
    solid_helpers = ("psv/solid/cowling_halfspace.hpp", "psv/solid/halfspace_moment.hpp",
                     "psv/solid/cowling_minors.hpp", "psv/solid/vti_cowling_spectrum.hpp")
    whole = ("psv/solid/cowling_whole_layer.hpp", "psv/solid/cowling_whole_layer_ad.hpp")
    separate = ("compliance/", "gravity/")
    for entry in (common,) + solid_helpers:
        check(entry, direct + lookup + separate + whole)
    for entry in whole:
        check(entry, direct + lookup + separate)
    integral = "gravity/analytical.hpp"
    sampled = "gravity/correction.hpp"
    phase = "gravity/phase_correction.hpp"
    cowling = "gravity/cowling_dispersion.hpp"
    check(integral, direct + lookup + whole + (common, "compliance/", sampled, phase, cowling))
    check(adapter, separate + (external, "psv/coupled/external_gravity.hpp"),
          required=("dispersion_interface.hpp", rayleigh))
    check(rayleigh, lookup + separate + (adapter, external))
    check(external, lookup + separate + (adapter, rayleigh))

    # The direct calculation has one route into the API. Neither correction
    # may reach it, even indirectly through another common header.
    for target, owner in ((cowling, "api_impl.hpp"), (adapter, cowling)):
        assert {name for name, edges in graph.items() if target in edges} == {owner}
    internal = direct + whole + solid_helpers + (common,)
    check(sampled, internal + (integral, phase, cowling))
    check(phase, internal + (sampled, cowling, "compliance/"), required=(integral,), stop_at=(integral,))
    check(cowling, tuple(name for name in internal if name != adapter) +
          (sampled, phase, integral, "compliance/"), required=(adapter,), stop_at=(adapter,))
    for entry in ("bindings.cpp", "disper26_c.cpp"):
        check(entry, internal + (integral,), required=(sampled, phase, cowling), stop_at=(phase, cowling))
    for entry in ("api_c.cpp", "disper26.cpp"):
        check(entry, internal + ("gravity/",))
    for entry in targets(("compliance/",)):
        check(entry, internal + ("gravity/",))
