"""FE sample set of random microstructures.

The comparison "numerical spread << microstructure spread" needs the
spread of the fracture outcome over random microstructures of one porosity.
That spread is computed with the FE reference only (CPU).  Each porosity of
the paper gets its existing generated microstructure plus seven new ones,
eight in total:

    porosity  existing      new seeds
    0.050     gen_p050_s1   101 ... 107
    0.065     gen_p065_s2   201 ... 207
    0.080     gen_p080_s3   301 ... 307

A new sample uses exactly the generator parameters stored with the existing
sample of its porosity (data/mesh/gen_p0XX_sY.json); only name and seed
differ.  A seed whose porosity cannot be calibrated is reported and skipped,
not replaced, so the set stays a plain list of seeds.  Files of a new sample
N = gen_pXXX_sSEED:

    data/mesh/ms/N.msh            not tracked by git (about 4 MB each); the
                                  generator reproduces a mesh bit for bit
                                  from its parameters (checked on
                                  gen_p050_s1)
    data/mesh/ms/N.json           parameters, statistics, pore polygons
    data/mesh/ms/MANIFEST.sha256  sha256 of every .msh of the set
    data/boundaries/ms/N.toml     porous-cooling boundary data
    configs/microstructures/N_adaptive.toml
                                  configs/gen_p050_s1_adaptive.toml with
                                  mesh_file and boundary_file replaced,
                                  reloaded with load_config and compared
                                  field by field with the template

``--pool`` writes the job file of tools/cpu_pool.py for the FE chains of
every sample with a configuration (out/fe/microstructures/N).  The existing
samples' chains are the main reference chains of the article.
The tool is idempotent: a sample whose files are present is not
regenerated.

    python tools/microstructure/sample_set.py [--porosity 0.05,0.065,0.08] [--pool <pool.json>]

Run with the CPU prefix.
"""

import argparse
import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "src", ROOT / "tools" / "microstructure"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import generate_porous as gp  # noqa: E402
from tmcore.config import load_config  # noqa: E402

# porosity -> (existing sample whose generator parameters are reused, new seeds)
PLAN = {0.05: ("gen_p050_s1", range(101, 108)),
        0.065: ("gen_p065_s2", range(201, 208)),
        0.08: ("gen_p080_s3", range(301, 308))}
TEMPLATE = ROOT / "configs" / "gen_p050_s1_adaptive.toml"
MESH_DIR = ROOT / "data" / "mesh" / "ms"
BOUNDARY_DIR = ROOT / "data" / "boundaries" / "ms"
CONFIG_DIR = ROOT / "configs" / "microstructures"
CHAIN_ROOT = ROOT / "out" / "fe" / "microstructures"
PYTHON = sys.executable
CPU_ENV = {"CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "SEQUENTIAL",
           "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
# Path fields that legitimately differ from the template.
SAMPLE_FIELDS = ("mesh_file", "boundary_file")


def sample_name(porosity, seed):
    """gen_p050_s101 for porosity 0.05 and seed 101."""
    return "gen_p%03d_s%d" % (round(porosity * 1000), seed)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_config(name):
    """Production template with this sample's mesh and boundary file; checked."""
    text = TEMPLATE.read_text(encoding="utf-8")
    replacements = (
        (r'(?m)^mesh_file = .*$', 'mesh_file = "data/mesh/ms/%s.msh"' % name),
        (r'(?m)^boundary_file = .*$', 'boundary_file = "data/boundaries/ms/%s.toml"' % name),
        (r'(?m)^# Generated microstructure gen_p050_s1 \(tools/microstructure/generate_porous.py\)\.$',
         "# Generated microstructure %s (tools/microstructure/generate_porous.py), FE sample set\n"
         "# (tools/microstructure/sample_set.py); everything else as configs/gen_p050_s1_adaptive.toml." % name),
    )
    for pattern, value in replacements:
        text, count = re.subn(pattern, value, text)
        if count != 1:
            raise ValueError("template line %r found %d times" % (pattern, count))
    path = CONFIG_DIR / ("%s_adaptive.toml" % name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    # Same numerical method and physics as the template, field by field.
    new = dataclasses.asdict(load_config(path))
    reference = dataclasses.asdict(load_config(TEMPLATE))
    differing = sorted(key for key in reference if key not in SAMPLE_FIELDS and new[key] != reference[key])
    if differing:
        raise ValueError("%s differs from the template in %s" % (path.name, differing))
    return path


def generate(porosity, seed, base_parameters):
    """Generate one new sample; returns its summary or None (porosity not reached)."""
    name = sample_name(porosity, seed)
    msh, boundary, info = MESH_DIR / (name + ".msh"), BOUNDARY_DIR / (name + ".toml"), MESH_DIR / (name + ".json")
    if msh.exists() and boundary.exists() and info.exists():
        return json.loads(info.read_text(encoding="utf-8"))
    parameters = {key: value for key, value in base_parameters.items() if key != "out_root"}
    parameters.update(name=name, seed=seed, sample_set="tools/microstructure/sample_set.py")
    return gp.generate_case(parameters, msh, boundary, info)


def write_manifest():
    lines = ["%s  %s" % (sha256(path), path.name) for path in sorted(MESH_DIR.glob("*.msh"))]
    (MESH_DIR / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def write_pool(path):
    """tools/cpu_pool.py job file: one FE chain per configured sample."""
    jobs = []
    for porosity, (_existing, seeds) in PLAN.items():
        for seed in seeds:
            name = sample_name(porosity, seed)
            config = CONFIG_DIR / ("%s_adaptive.toml" % name)
            if not config.exists():
                continue
            out = CHAIN_ROOT / name
            jobs.append({"name": "fe_" + name,
                         "argv": [PYTHON, "-B", "-u", str(ROOT / "tools" / "fe_chain.py"),
                                  config.as_posix(), out.as_posix()],
                         "env": dict(CPU_ENV),
                         "stdout": out.as_posix() + ".out", "stderr": out.as_posix() + ".err"})
    pool = {"max_parallel": 3, "min_free_gb": 1.5, "settle_s": 180, "poll_s": 60, "jobs": jobs}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(pool, indent=1)
    json.loads(text)
    Path(path).write_text(text + "\n", encoding="utf-8")
    return len(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--porosity", default="0.05,0.065,0.08", help="comma-separated porosities of PLAN")
    parser.add_argument("--pool", default=None, help="write the cpu_pool job file here")
    args = parser.parse_args()
    for porosity in (float(item) for item in args.porosity.split(",")):
        existing, seeds = PLAN[porosity]
        base = json.loads((ROOT / "data" / "mesh" / (existing + ".json")).read_text(encoding="utf-8"))["parameters"]
        for seed in seeds:
            summary = generate(porosity, seed, base)
            name = sample_name(porosity, seed)
            if summary is None:
                print("%s: porosity %.3f not reached, skipped" % (name, porosity), flush=True)
                continue
            write_config(name)
            stats = summary["mesh_statistics"]
            print("%s: porosity %.4f (meshed %.4f), %d pores, %d vertices, min ligament %.3f um"
                  % (name, summary["porosity_polygons"], stats["porosity_meshed"],
                     summary["pore_statistics"]["pores"], stats["vertices"],
                     summary["pore_statistics"]["min_ligament_um"]), flush=True)
    print("manifest: %d meshes" % write_manifest())
    if args.pool:
        print("pool: %d jobs -> %s" % (write_pool(args.pool), args.pool))


if __name__ == "__main__":
    main()
