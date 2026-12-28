import os
import subprocess
import sys
from pathlib import Path

_GUARD_ENV = "CRYPTOGUARD_RGCN_V2_ISOLATED_ACTIVE"
_TIMEOUT_SECONDS = 600


def test_rgcn_v2_cases_isolated() -> None:
    if os.environ.get(_GUARD_ENV) == "1":
        raise RuntimeError("Recursive invocation of isolated RGCN v2 test wrapper.")

    tests_dir = Path(__file__).resolve().parent
    cryptoguard_dir = tests_dir.parent
    cases_path = tests_dir / "rgcn_v2_cases.py"
    pythonpath_parts = [str(cryptoguard_dir / "scripts"), str(cryptoguard_dir / "src")]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)

    env = os.environ.copy()
    env.update(
        {
            "PYTHONHASHSEED": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
            _GUARD_ENV: "1",
        }
    )
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-W",
        "error::RuntimeWarning",
        "-W",
        "error::UserWarning",
        str(cases_path),
    ]
    subprocess.run(cmd, cwd=cryptoguard_dir, env=env, check=True, timeout=_TIMEOUT_SECONDS)
