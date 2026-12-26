"""Compatibility entry point for the backtesting.py example project.

The implementation lives in ``examples/backtesting_project/`` so the example
can also be run as a module.  From the repository root::

    python examples/with_backtesting.py --save examples/_output/with_backtesting.html
    python examples/with_backtesting.py          # opens a browser
"""

if __package__:
    from .backtesting_project.run import main
    from .backtesting_project.strategy import SmaCross, make_data
else:  # Direct script execution puts ``examples/`` on sys.path.
    from backtesting_project.run import main
    from backtesting_project.strategy import SmaCross, make_data

__all__ = ["SmaCross", "make_data", "main"]


if __name__ == "__main__":
    main()
