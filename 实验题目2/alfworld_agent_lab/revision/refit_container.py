"""Prepare a CPU fitting environment in the persistent lab volume and rerun the saved-data demo."""
from pathlib import Path
import subprocess
import sys
import venv


def main():
    env=Path("/opt/course-refit/python311")
    python=env/"bin/python"
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(env)
    check=[str(python),"revision/check_fit_env.py"]
    if subprocess.run(check).returncode:
        subprocess.run([str(python),"-m","pip","install","--disable-pip-version-check",
                        "-r","revision/requirements-fit.txt"],check=True)
        subprocess.run(check,check=True)
    return subprocess.call([str(python),"-X","utf8","-m","revision.refit_check"])


if __name__=="__main__":
    sys.exit(main())
