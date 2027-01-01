"""
Tao with the bunch engine (``global%bunch_engine``) against Tao with standard
tracking.

A beam file written by Tao is rewritten with equal and with unequal
macroparticle charges, and with the arrival time once as ``time + timeOffset``
and once with no offset (z is then many meters). Each of these goes through a
lattice of ``bunch_engine_test/``. Compared with standard tracking are every
beam in Tao's dump file and Tao's bunch parameters at every element and at the
points of a comb (``comb_ds_save``).

The Fortran program in ``bunch_engine_test/`` tests the engine itself. This
file tests what Tao adds: reading a beam, the time offset, saving and dumping
beams, and the bunch parameters from the moments that the engine returns.

By default the CPU backends are tested. To test others::

    pytest test_bunch_engine_tao.py --bunch-engine=cpu64,cpu32,gpu32,gpu64
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import pytest

from conftest import TESTS_ROOT

h5py = pytest.importorskip("h5py")

LATTICE_DIR = TESTS_ROOT / "bunch_engine_test"

# The tolerance is on the rms difference of a coordinate over the rms size of
# the bunch: what the precision of the kernels allows.
TOLERANCE = {"cpu64": 1e-5, "gpu64": 1e-5, "cpu32": 1e-2, "gpu32": 1e-2}

N_PARTICLE = 1000
GOLDEN_RATIO = 0.6180339887498949


class Case(NamedTuple):
    #: Number of elements in the lattice.
    n_ele: int
    #: Normalized emittance of the beam. rk_abs: large, so that particles are lost.
    norm_emit: float
    bunch_charge: float
    #: Arrival time of the bunch [s]. 60 periods of 1.3 GHz: the bunch comes
    #: that much late, as one from an earlier stage of a simulation does.
    time_offset: float
    #: Also test a beam file with the arrival time in ``time`` itself?
    no_offset_too: bool


CASES = {
    # A multipass linac in absolute time.
    "linac_abs": Case(47, 1e-6, 1e-9, 60 / 1.3e9, True),
    # All collective effects, and a beam that fits the wiggler.
    "s2e": Case(53, 1e-7, 1e-10, 0.0, False),
    # Runge-Kutta cavities with apertures.
    "rk_abs": Case(38, 2e-4, 1e-9, 60 / 1.3e9, True),
}

# Lattices for the comb, which cuts the elements into slices. Besides those above:
COMB_CASES = {
    **CASES,
    # Runge-Kutta cavities that are longer than their field.
    "rk_cav": Case(17, 1e-7, 1e-10, 0.0, False),
    # An element that Bmad tracks between ones that the engine tracks, and CSR.
    "refuse": Case(17, 1e-7, 1e-10, 60 / 1.3e9, False),
}


def run_tao(
    bmad_bin: pathlib.Path,
    work_dir: pathlib.Path,
    lattice: str,
    engine: str,
    commands: list[str],
) -> str:
    """Run Tao in work_dir on a lattice of bunch_engine_test/. Returns what it printed."""
    work_dir.mkdir()
    startup = [
        f"set global bunch_engine = {engine}",
        *commands,
        "quit",
        "",
    ]
    (work_dir / "run.tao").write_text("\n".join(startup))
    result = subprocess.run(
        [
            str(bmad_bin / "tao"),
            "-noplot",
            "-init_file",
            str(LATTICE_DIR / "tao.init"),
            "-lattice_file",
            str(LATTICE_DIR / f"{lattice}.bmad"),
            "-startup_file",
            "run.tao",
        ],
        cwd=work_dir,
        env=dict(os.environ, OMP_NUM_THREADS="2", OMP_WAIT_POLICY="passive"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = result.stdout + result.stderr
    (work_dir / "out.txt").write_text(output)
    assert result.returncode == 0, f"Tao failed in {work_dir}:\n{output[-2000:]}"
    return output


def particle_groups(file: h5py.File) -> list[str]:
    """The names of the particle groups of a beam file, in order."""
    names = []

    def visit(name, item):
        if isinstance(item, h5py.Group) and "momentum" in item and "position" in item:
            names.append(name)

    file.visititems(visit)
    return sorted(
        names, key=lambda s: [int(x) if x.isdigit() else x for x in s.split("/")]
    )


def record(group: h5py.Group, name: str) -> np.ndarray:
    """A record in SI units. A constant record is only an attribute."""
    item = group[name]
    if isinstance(item, h5py.Dataset):
        value = item[()]
    else:
        value = np.full(int(np.max(item.attrs.get("shape", [1]))), item.attrs["value"])
    return np.asarray(value, float) * item.attrs.get("unitSI", 1.0)


def copy_attrs(attrs) -> dict:
    """The attributes of a record without those that describe its values."""
    skip = ("value", "shape", "minValue", "maxValue")
    return {key: value for key, value in attrs.items() if key not in skip}


def rewrite_beam(
    source: pathlib.Path,
    dest: pathlib.Path,
    case: Case,
    unequal_charges: bool,
    time_in_offset: bool,
) -> None:
    """Copy a beam file, changing where the arrival time is and the charges."""
    shutil.copy(source, dest)
    with h5py.File(dest, "r+") as file:
        group = file[particle_groups(file)[0]]
        time = record(group, "time")
        if "timeOffset" in group:
            time = time + record(group, "timeOffset").flat[0]
        n = len(time)
        if time_in_offset:
            new = {"time": time, "timeOffset": np.full(n, case.time_offset)}
        else:
            new = {"time": time + case.time_offset, "timeOffset": np.zeros(n)}

        for name, value in new.items():
            attrs = copy_attrs(group[name].attrs)
            attrs["unitSI"] = 1.0
            del group[name]
            group.create_dataset(name, data=value).attrs.update(attrs)

        if unequal_charges:
            # Spread over three decades, and not correlated with the coordinates.
            charge = 10 ** (-3 * ((np.arange(n) * GOLDEN_RATIO) % 1))
            charge *= case.bunch_charge / charge.sum()
            attrs = copy_attrs(group["weight"].attrs)
            del group["weight"]
            data = charge / attrs.get("unitSI", 1.0)
            group.create_dataset("weight", data=data).attrs.update(attrs)


def read_beams(path: pathlib.Path) -> list[tuple[str, list[str], dict]]:
    """Every beam of a dump file: name, the names of its records, and the records compared."""
    names = (
        "position/x",
        "position/y",
        "momentum/x",
        "momentum/y",
        "momentum/z",
        "totalMomentum",
        "weight",
        "particleStatus",
    )
    beams = []
    with h5py.File(path, "r") as file:
        for group_name in particle_groups(file):
            group = file[group_name]
            data = {name: record(group, name) for name in names if name in group}
            if "totalMomentumOffset" in group:
                data["totalMomentum"] = (
                    data["totalMomentum"] + record(group, "totalMomentumOffset").flat[0]
                )
            time = record(group, "time")
            data["time"] = time - time.mean()
            data["time_mean"] = time.mean()
            if "timeOffset" in group:
                data["time_mean"] += record(group, "timeOffset").flat[0]
            beams.append((group_name, sorted(group.keys()), data))
    return beams


def compare_dumps(ref_path: pathlib.Path, path: pathlib.Path) -> tuple[float, list[str]]:
    """
    Largest rms difference of a coordinate over its spread, and what differs
    in the structure of the files or in which particles are alive.
    """
    ref_beams = read_beams(ref_path)
    beams = read_beams(path)
    if [beam[0] for beam in ref_beams] != [beam[0] for beam in beams]:
        return np.inf, [f"{len(beams)} beams against {len(ref_beams)}"]

    worst = 0.0
    notes = []
    for (name, ref_records, ref), (_, records, beam) in zip(ref_beams, beams):
        if ref_records != records:
            notes.append(f"records of {name}")
        alive = np.ones(len(ref["time"]), bool)
        if "particleStatus" in ref:
            alive = ref["particleStatus"] == 1
            if np.any(alive != (beam["particleStatus"] == 1)):
                notes.append(f"survivors of {name}")
            alive = alive & (beam["particleStatus"] == 1)

        ref_time = ref["time"][alive] - ref["time"][alive].mean()
        time = beam["time"][alive] - beam["time"][alive].mean()
        sigma_t = ref_time.std()
        worst = max(worst, np.sqrt(np.mean((ref_time - time) ** 2)) / sigma_t)

        # The arrival time of the bunch as a whole, to 1e-3 of the tolerance.
        ref_mean = ref["time"][alive].mean() + ref["time_mean"]
        mean = beam["time"][alive].mean() + beam["time_mean"]
        worst = max(worst, abs(ref_mean - mean) / sigma_t * 1e-3)

        for key, ref_value in ref.items():
            if key in ("time", "time_mean", "particleStatus") or key not in beam:
                continue
            u = ref_value[alive]
            v = beam[key][alive]
            rms = np.sqrt(np.mean((u - v) ** 2))
            spread = u.std()
            largest = abs(u).max()
            if spread > 1e-14 * largest and spread > 0:
                worst = max(worst, rms / spread)
            elif largest > 0:
                worst = max(worst, rms / largest)
            else:
                worst = max(worst, rms)
    return worst, notes


def read_bunch_params(work_dir: pathlib.Path) -> dict[str, np.ndarray]:
    """Tao's bunch parameters at every element, from the output of "pipe bunch_params"."""
    params: dict[str, list[float]] = {}
    for line in (work_dir / "bunch.txt").read_text().splitlines():
        words = line.strip().split(";")
        if len(words) > 3 and words[1] in ("REAL", "INT"):
            params.setdefault(words[0], []).append(float(words[3]))
    return {key: np.array(value) for key, value in params.items()}


def compare_bunch_params(
    ref_dir: pathlib.Path, work_dir: pathlib.Path, tol: float
) -> list[str]:
    """Emittances, beam sizes, correlations and the number of live particles at every element."""
    ref = read_bunch_params(ref_dir)
    params = read_bunch_params(work_dir)
    tiny = 1e-300
    bad = []
    for key, a in ref.items():
        if key not in params or len(a) != len(params[key]):
            bad.append(f"{key} missing")
            continue
        diff = np.abs(a - params[key])
        limit = tol
        if key.startswith("n_particle"):
            error = diff.max()
            limit = 0
        elif key.startswith("sigma_") and key[6:].isdigit():
            # <u v> over the two beam sizes
            i, j = key[6], key[7]
            error = np.max(diff / np.sqrt(ref[f"sigma_{i}{i}"] * ref[f"sigma_{j}{j}"] + tiny))
        elif key == "sigma_t":
            # Tao's own is <t^2> - <t>^2, which loses digits when t is large.
            error = np.max(diff / (a + tiny))
            limit = max(tol, 1e-3)
        elif "emit" in key or key.startswith("charge") or key in ("s", "t"):
            error = np.max(diff / np.maximum(np.abs(a), tiny))
        else:
            continue
        if error > limit:
            bad.append(f"{key} {error:.0e}")
    return bad


def engines(request: pytest.FixtureRequest) -> list[str]:
    names = str(request.config.getoption("--bunch-engine")).split(",")
    unknown = [name for name in names if name not in TOLERANCE]
    assert not unknown, f"--bunch-engine: unknown {unknown}"
    return names


def track_commands(beam_file: pathlib.Path, case: Case, dump_file: str) -> list[str]:
    """Tao commands: track the beam of a file, dump beams, write the bunch parameters."""
    return [
        f"set beam_init position_file = {beam_file}",
        "set beam_init n_particle = 0",
        "set beam_init bunch_charge = 0",
        f"set beam dump_file = {dump_file}",
        "set global track_type = beam",
        *(
            f"pipe -append bunch.txt bunch_params {ix_ele}|model"
            for ix_ele in range(1, case.n_ele + 1)
        ),
    ]


def make_beam(
    bmad_bin: pathlib.Path, tmp_path: pathlib.Path, lattice: str, case: Case
) -> pathlib.Path:
    """A beam at the start of the lattice, written by Tao with standard tracking."""
    work_dir = tmp_path / "make_beam"
    run_tao(
        bmad_bin,
        work_dir,
        lattice,
        "standard",
        [
            f"set beam_init a_norm_emit = {case.norm_emit}",
            f"set beam_init b_norm_emit = {case.norm_emit}",
            f"set beam_init bunch_charge = {case.bunch_charge}",
            f"set beam_init n_particle = {N_PARTICLE}",
            "set global track_type = beam",
            "write beam -hdf5 -at BEGINNING beam.h5",
        ],
    )
    return work_dir / "beam.h5"


def engine_notes(output: str, engine: str) -> list[str]:
    """Was the run tracked by what it should have been tracked by?"""
    notes = []
    used = "Bunch engine (" in output
    if engine == "standard" and used:
        notes.append("engine used although off")
    if engine != "standard" and f"Bunch engine ({engine}" not in output:
        notes.append("engine not used")
    if "[ERROR" in output or "standard tracking instead" in output:
        notes.append("error message, see out.txt")
    return notes


@pytest.mark.parametrize(("lattice",), [pytest.param(name) for name in CASES])
def test_tao_bunch_engine(
    lattice: str,
    bmad_bin: pathlib.Path,
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
) -> None:
    case = CASES[lattice]
    first_beam = make_beam(bmad_bin, tmp_path, lattice, case)

    # (unequal charges?, time in timeOffset?, engine)
    runs = []
    for unequal in (False, True):
        for in_offset in (True, False) if case.no_offset_too else (True,):
            beam_file = tmp_path / f"beam_{unequal:d}{in_offset:d}.h5"
            rewrite_beam(first_beam, beam_file, case, unequal, in_offset)
            for engine in ["standard", *engines(request)]:
                runs.append((unequal, in_offset, engine))

    def run(key: tuple[bool, bool, str]) -> str:
        unequal, in_offset, engine = key
        beam_file = tmp_path / f"beam_{unequal:d}{in_offset:d}.h5"
        work_dir = tmp_path / f"{engine}_{unequal:d}{in_offset:d}"
        commands = track_commands(beam_file, case, "dump.h5")
        return run_tao(bmad_bin, work_dir, lattice, engine, commands)

    with ThreadPoolExecutor(3) as pool:
        outputs = dict(zip(runs, pool.map(run, runs)))

    failures = []
    for unequal, in_offset, engine in runs:
        work_dir = tmp_path / f"{engine}_{unequal:d}{in_offset:d}"
        notes = engine_notes(outputs[unequal, in_offset, engine], engine)
        tol = TOLERANCE.get(engine, TOLERANCE["cpu64"])

        # Everything against standard tracking with the time offset in the file.
        # That also tests that standard Tao does not depend on where the time is.
        ref_dir = tmp_path / f"standard_{unequal:d}1"
        if work_dir != ref_dir:
            error, dump_notes = compare_dumps(ref_dir / "dump.h5", work_dir / "dump.h5")
            notes += dump_notes
            if not error < tol:
                notes.append(f"dump differs by {error:.1e} (tolerance {tol:.0e})")

        if engine != "standard":
            ref_dir = tmp_path / f"standard_{unequal:d}{in_offset:d}"
            bad = compare_bunch_params(ref_dir, work_dir, max(tol, 1e-4))
            if bad:
                notes.append("bunch parameters: " + ", ".join(bad))

        if notes:
            charges = "unequal" if unequal else "equal"
            where = "time offset" if in_offset else "no time offset"
            failures.append(f"{engine}, {charges} charges, {where}: " + "; ".join(notes))

    assert not failures, "\n".join(failures)


#: What "pipe bunch_comb" is asked for.
COMB_CENTROID = ("x", "px", "y", "py", "z", "pz")
COMB_SIGMA = tuple(f"sigma.{i}{j}" for i in range(1, 7) for j in range(i, 7))
COMB_EMIT = ("a.norm_emit", "b.norm_emit", "c.norm_emit")
COMB_WHO = (
    *("s", "t", "p0c", "charge_live", "n_particle_live", "ix_ele"),
    *COMB_CENTROID,
    *COMB_SIGMA,
    *COMB_EMIT,
)


def comb_commands(beam_file: pathlib.Path, ds_save: float) -> list[str]:
    """Tao commands: track the beam of a file and write the points of the comb."""
    return [
        f"set beam_init position_file = {beam_file}",
        "set beam_init n_particle = 0",
        "set beam_init bunch_charge = 0",
        f"set beam comb_ds_save = {ds_save}",
        "set global track_type = beam",
        *(f"pipe -append comb_{who}.txt bunch_comb {who}" for who in COMB_WHO),
    ]


def read_comb(work_dir: pathlib.Path) -> dict[str, np.ndarray]:
    """The points of the comb, from the output of "pipe bunch_comb"."""
    comb = {}
    for who in COMB_WHO:
        lines = (work_dir / f"comb_{who}.txt").read_text().splitlines()
        comb[who] = np.array([float(x.split(";")[1]) for x in lines if ";" in x])
    return comb


def compare_combs(ref_dir: pathlib.Path, work_dir: pathlib.Path, tol: float) -> list[str]:
    """The places of the points, and the bunch parameters there."""
    ref = read_comb(ref_dir)
    comb = read_comb(work_dir)
    if len(ref["s"]) < 10:
        return ["no comb from standard tracking"]
    if len(comb["s"]) != len(ref["s"]):
        return [f"{len(comb['s'])} points against {len(ref['s'])}"]

    error = {"s": np.abs(comb["s"] - ref["s"]) / 1e-9 * tol}
    for who in ("n_particle_live", "ix_ele"):
        error[who] = np.abs(comb[who] - ref[who])
    for who in ("p0c", "charge_live", *COMB_EMIT):
        error[who] = np.abs(comb[who] / ref[who] - 1)
    size = [np.sqrt(ref[f"sigma.{i}{i}"]) for i in range(1, 7)]
    for i, who in enumerate(COMB_CENTROID):
        error[who] = np.abs(comb[who] - ref[who]) / size[i]
    for who in COMB_SIGMA:
        i, j = int(who[-2]) - 1, int(who[-1]) - 1
        error[who] = np.abs(comb[who] - ref[who]) / (size[i] * size[j])
    error["t"] = np.abs(comb["t"] - ref["t"]) * 299792458.0 / size[4]
    return [f"{who} {e.max():.0e}" for who, e in error.items() if not e.max() <= tol]


@pytest.mark.parametrize(("lattice",), [pytest.param(name) for name in COMB_CASES])
def test_tao_bunch_engine_comb(
    lattice: str,
    bmad_bin: pathlib.Path,
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
) -> None:
    case = COMB_CASES[lattice]
    beam_file = tmp_path / "beam.h5"
    first_beam = make_beam(bmad_bin, tmp_path, lattice, case)
    rewrite_beam(first_beam, beam_file, case, True, True)
    names = ["standard", *engines(request)]

    # A spacing that does not divide the lengths of the elements: where it does,
    # round-off decides which points standard tracking leaves out.
    def run(engine: str) -> str:
        commands = comb_commands(beam_file, 0.0973)
        return run_tao(bmad_bin, tmp_path / engine, lattice, engine, commands)

    with ThreadPoolExecutor(3) as pool:
        outputs = dict(zip(names, pool.map(run, names)))

    failures = []
    for engine in names:
        notes = engine_notes(outputs[engine], engine)
        if engine != "standard":
            tol = max(TOLERANCE[engine], 1e-4)
            notes += compare_combs(tmp_path / "standard", tmp_path / engine, tol)
        if notes:
            failures.append(f"{engine}: " + "; ".join(notes))
    assert not failures, "\n".join(failures)


def test_tao_bunch_engine_random_seed(
    bmad_bin: pathlib.Path, tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """The radiation fluctuations follow Tao's random_seed, and all of its bits count."""
    lattice = "arc_err"
    beam_file = make_beam(bmad_bin, tmp_path, lattice, Case(0, 1e-6, 1e-10, 0.0, False))
    seeds = {"a": 1, "again": 1, "b": 2, "c": 1 + 65536}

    def run(key: tuple[str, str]) -> str:
        engine, name = key
        work_dir = tmp_path / f"{engine}_{name}"
        commands = [
            f"set beam_init position_file = {beam_file}",
            "set beam_init n_particle = 0",
            "set beam_init bunch_charge = 0",
            "set bmad_com radiation_fluctuations_on = T",
            f"set global random_seed = {seeds[name]}",
            "set global track_type = beam",
            "pipe -append bunch.txt bunch_params END|model",
        ]
        output = run_tao(bmad_bin, work_dir, lattice, engine, commands)
        assert not engine_notes(output, engine)
        return (work_dir / "bunch.txt").read_text()

    keys = [(engine, name) for engine in engines(request) for name in seeds]
    with ThreadPoolExecutor(3) as pool:
        result = dict(zip(keys, pool.map(run, keys)))

    for engine in engines(request):
        first = result[engine, "a"]
        assert "sigma_11" in first
        assert result[engine, "again"] == first, f"{engine}: same seed, other result"
        for name in ("b", "c"):
            assert result[engine, name] != first, f"{engine}: other seed, same result"


def test_tao_bunch_engine_comb_no_gaps(bmad_bin: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Where the spacing divides the length of an element there is a point at every multiple."""
    lattice = "linac_abs"
    case = COMB_CASES[lattice]
    beam_file = make_beam(bmad_bin, tmp_path, lattice, case)
    commands = comb_commands(beam_file, 0.1)
    output = run_tao(bmad_bin, tmp_path / "cpu64", lattice, "cpu64", commands)
    assert not engine_notes(output, "cpu64")

    s = read_comb(tmp_path / "cpu64")["s"]
    ix_ele = read_comb(tmp_path / "cpu64")["ix_ele"]
    step = np.diff(s)
    assert step.min() > 0.1 - 1e-9
    # Between two points of the same element
    assert step[ix_ele[1:] == ix_ele[:-1]].max() < 0.2 - 1e-9


def read_ascii_dump(path: pathlib.Path) -> tuple[list, np.ndarray]:
    """
    An ASCII dump file: the header lines with the state and location of every
    particle, and the numbers. The columns phase_x and phase_y are left out:
    the engine does not track them.
    """
    header: list = []
    rows = []
    names: list[str] = []
    keep: list[int] = []
    for line in path.read_text().splitlines():
        if line.startswith("#!"):
            names = line[2:].split()
            keep = [i for i, name in enumerate(names) if not name.startswith("phase_")]
            header.append([names[i] for i in keep])
        elif line.startswith("#"):
            header.append(line)
        elif line.strip():
            words = line.split()
            text_columns = ("state", "location")
            header.append([words[i] for i in keep if names[i] in text_columns])
            rows.append([float(words[i]) for i in keep if names[i] not in text_columns])
    return header, np.array(rows)


def test_tao_bunch_engine_ascii_dump(bmad_bin: pathlib.Path, tmp_path: pathlib.Path) -> None:
    lattice = "linac_abs"
    case = CASES[lattice]
    beam_file = tmp_path / "beam.h5"
    rewrite_beam(make_beam(bmad_bin, tmp_path, lattice, case), beam_file, case, True, True)

    dumps = []
    for engine in ("standard", "cpu64"):
        work_dir = tmp_path / engine
        commands = track_commands(beam_file, case, "dump.dat")
        output = run_tao(bmad_bin, work_dir, lattice, engine, commands)
        assert not engine_notes(output, engine)
        dumps.append(read_ascii_dump(work_dir / "dump.dat"))

    (ref_header, ref_rows), (header, rows) = dumps
    assert ref_header == header
    assert ref_rows.shape == rows.shape
    spread = ref_rows.std(0)
    varies = spread > 1e-13 * abs(ref_rows).max(0)
    error = np.sqrt(np.mean((ref_rows - rows) ** 2, 0)) / (spread + 1e-300)
    assert np.max(error * varies) < TOLERANCE["cpu64"]
