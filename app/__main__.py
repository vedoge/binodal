"""``python -m app`` entry point for the Tkinter control panel."""

from __future__ import annotations

import tkinter as tk

from app.app import binodal_app


def main() -> None:
    """Build the control panel and run the Tk event loop.

    :return: None.
    :rtype: None
    """
    root = tk.Tk()
    binodal_app(root)
    root.mainloop()


if __name__ == "__main__":
    main()
