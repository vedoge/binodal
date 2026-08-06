from __future__ import annotations

from collections import UserList
from typing import Iterable, Optional, Union, overload

from model.thermo.phase import binary_phase

from .common_tangent import common_tangent


class tangent_list(UserList):
    """List of common tangents connecting phases in a system.

    Extends UserList to behave like a plain list of common_tangent objects
    (integer/slice indexing, iteration, len) while providing phase-pair lookup.
    """

    def __init__(self, tangents: Optional[Iterable[common_tangent]] = None) -> None:
        """Initialize tangent list from collection or empty.

        :param tangents: Iterable of common_tangent objects or None.
        :type tangents: Optional[Iterable[common_tangent]]
        """
        super().__init__()
        if tangents is not None:
            for tangent in tangents:
                self.append(tangent)

    def append(self, tangent: common_tangent) -> None:
        """Append a common tangent to the list.

        :param tangent: Tangent to append.
        :type tangent: common_tangent
        :raises TypeError: If tangent is not a common_tangent object.
        """
        if not isinstance(tangent, common_tangent):
            raise TypeError(
                "Can only append common_tangent objects to tangent_list.")
        super().append(tangent)

    @overload
    def __getitem__(self, index: int) -> common_tangent: ...
    @overload
    def __getitem__(self, index: slice) -> tangent_list: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[common_tangent, tangent_list]:
        """Get tangent(s) by index or slice.

        Integer indexing returns a single common_tangent; slice indexing
        returns a new tangent_list with selected tangents.

        :param index: Integer index or slice.
        :type index: int or slice
        :return: Single tangent or new tangent_list.
        :rtype: common_tangent or tangent_list
        """
        result = super().__getitem__(index)
        if isinstance(index, slice):
            return tangent_list(result)
        return result

    def __setitem__(self, index: int, tangent: common_tangent) -> None:
        """Set tangent at index in list.

        :param index: Position in list.
        :type index: int
        :param tangent: Tangent to store.
        :type tangent: common_tangent
        :raises TypeError: If tangent is not a common_tangent object.
        """
        if not isinstance(tangent, common_tangent):
            raise TypeError(
                "Can only set common_tangent objects in tangent_list.")
        super().__setitem__(index, tangent)

    def between(self, ph1: binary_phase, ph2: binary_phase) -> tangent_list:
        """Find common tangents connecting two phases.

        Returns tangents that connect ph1 and ph2. Match is order-independent
        since common_tangent.validate may swap ph1/ph2 to keep x1 < x2.
        Passing the same phase twice finds self-tangents (miscibility-gap bridges).

        :param ph1: First phase.
        :type ph1: binary_phase
        :param ph2: Second phase (or same phase for self-tangents).
        :type ph2: binary_phase
        :return: Subset of tangents connecting the two phases.
        :rtype: tangent_list
        """
        return tangent_list(
            tangent for tangent in self.data
            if (tangent.ph1 == ph1 and tangent.ph2 == ph2)
            or (tangent.ph1 == ph2 and tangent.ph2 == ph1)
        )
