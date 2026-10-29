"""Permite `python -m evoforest ...` sem instalar o pacote."""

import sys

from .cli.main import main

sys.exit(main())
