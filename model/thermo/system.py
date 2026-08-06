import sys
from typing import Any
from model.thermo.phase import binary_phase
import model.thermo.component as component


class binary_system:
    """Collection of phases in a binary system.

    Container for multiple binary_phase objects representing different crystal
    structures or solution models of the same two-component system.

    :ivar list_of_phases: List of phases in the system.
    """

    list_of_phases: list[binary_phase]

    def __init__(self, *args: binary_phase):
        """Initialize system with phases.

        :param args: Variable number of binary_phase objects.
        :type args: binary_phase
        """
        self.list_of_phases = [*args]

    def __getitem__(self, i: int) -> binary_phase:
        """Get phase by index.

        :param i: Index in the phase list.
        :type i: int
        :return: Phase at index i.
        :rtype: binary_phase
        """
        return self.list_of_phases[i]

    def __iter__(self):
        """Iterate over phases in system.

        :return: Iterator over phases.
        :rtype: iterator
        """
        return iter(self.list_of_phases)

    def __len__(self) -> int:
        """Get number of phases in system.

        :return: Number of phases.
        :rtype: int
        """
        return len(self.list_of_phases)


if __name__ == "__main__":
    sys.exit(
        "This script is not runnable. Read the README in the root directory for instructions")
