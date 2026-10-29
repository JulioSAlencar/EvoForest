"""Interface de linha de comando do EvoForest.

Cada subcomando e um modulo com duas funcoes: `add_parser(subparsers)`, que
declara suas flags, e `execute(args)`, que faz o trabalho. Acrescentar um
subcomando e escrever o modulo e registra-lo em main.SUBCOMMANDS.
"""
