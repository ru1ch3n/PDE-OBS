"""Adapters of :mod:`pdeobs.bench` (phase 2, part C).

  upstream   the pinned-checkout verifier: a third-party checkout is accepted only at its pinned commit, clean, with every
             pinned file equal to its recorded SHA-256 (fail closed; nothing upstream is ever vendored or redistributed)
  cno        tier A: camlab CNO2d_classic (@6e765198) + the NVIDIA StyleGAN3 filtered_lrelu plugin, imported unchanged from
             the user's checkout; CUDA only, toolchain gate, node-local TORCH_EXTENSIONS_DIR (component M05)
  senseiver  tier A: OrchardLANL Senseiver (@e443eb0c) Encoder / Decoder / PositionalEncoder, imported unchanged from the
             user's checkout; senseiver_v2 wiring (component M06; PI decision on vendoring open: adapter is the default)
  campaign   tier B (internal): the campaign bridge that runs October / follow-up / five-family / expansion code in a separate
             process with recorded code hashes (fixtures and receipts only)

Nothing here imports torch or third-party code at import time; each adapter verifies before it imports.
Command line: ``python -m pdeobs.bench.adapters --help``.
"""
from __future__ import annotations

ADAPTERS = ("upstream", "cno", "senseiver", "campaign")

__all__ = ["ADAPTERS"]
