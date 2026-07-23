import sys
from typing import Any
import model.thermo.phase as phase
import model.thermo.component as component


class system:
    list_of_phases: list[phase.binary_phase]

    def __init__(self, *args):
        ...


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
