"""Compatibility helpers for command-line parsing on Python 3.8."""

from __future__ import annotations

import argparse


class BooleanOptionalAction(argparse.Action):
    """Python 3.8-compatible ``--flag`` / ``--no-flag`` action."""

    def __init__(
        self,
        option_strings,
        dest,
        default=None,
        type=None,
        choices=None,
        required=False,
        help=None,
        metavar=None,
    ):
        expanded = []
        for option in option_strings:
            expanded.append(option)
            if option.startswith("--"):
                expanded.append("--no-" + option[2:])
        super().__init__(
            option_strings=expanded,
            dest=dest,
            nargs=0,
            default=default,
            type=type,
            choices=choices,
            required=required,
            help=help,
            metavar=metavar,
        )

    def __call__(self, parser, namespace, values, option_string=None):
        del parser, values
        setattr(namespace, self.dest, not option_string.startswith("--no-"))


__all__ = ["BooleanOptionalAction"]
