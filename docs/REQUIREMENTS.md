# Universal Converter: requirements

This document describes what version 1.1.0 does.

## Purpose

To convert files between formats from one command or function, chaining converters when no
single one does the job.

## Users

- Someone converting files on the command line.
- A developer calling the converters from Python.

## Functional requirements

| ID | The library must | Where |
|---|---|---|
| F1 | find converters and pick one for a format pair by priority | `registry.py` |
| F2 | plan a route through several converters when there is no direct one | `registry.py` |
| F3 | run a route using temporary intermediate files | `pipeline.py` |
| F4 | offer the commands `--list`, `--route`, `--doctor` and `--direct` | `__init__.py` |
| F5 | report which conversions work with the installed packages and programs | `--doctor` |
| F6 | refuse to unpickle a PyTorch checkpoint unless the caller opts in | `converters/ai.py` |

The formats handled by each converter are listed in the
[README](../README.md#supported-conversions).

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | The core installs without any other package | `core-only` job in CI |
| N2 | Optional packages are imported only when a conversion needs them | code review |
| N3 | No advertised pair answers "unsupported" | `tests/` |
| N4 | Works on Python 3.9 to 3.13 | CI matrix |

## Environment

Python 3.9 or later. Audio and video conversion also need the `ffmpeg` program.

## Out of scope

- Keeping styling, images, tables or layout when converting documents.
- Parsing the full Terraform (HCL) grammar.
- Shapefiles and the other formats removed in 1.1.0.
