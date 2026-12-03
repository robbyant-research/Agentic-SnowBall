"""Write explicit model settings to a new experiment protocol before freezing it."""

import sys

from snowball.cli import main as snowball
from snowball.transport.configure import configure_models as configure_models


def main():
    snowball(['configure', *sys.argv[1:]])


if __name__ == '__main__':
    main()
