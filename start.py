"""First-run launcher. Uses only the standard library until setup completes."""

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def setup():
    if sys.version_info < (3, 11):  # noqa: UP036 - explain unsupported system interpreters
        raise SystemExit("Install Python 3.11 or newer, then try again.")
    if PYTHON.exists() and not subprocess.call(
        [str(PYTHON), "-c", "import cryptography, numpy, psutil"],
        stderr=subprocess.DEVNULL,
    ):
        return
    print(
        "\nCable Compute will create a local .venv and install the packages in requirements.txt from PyPI."
    )
    if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("Setup cancelled.")
    venv.create(ENV, with_pip=True)
    subprocess.run(
        [str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
        check=True,
    )


def run(*args):
    return subprocess.call([str(PYTHON), str(ROOT / "cable.py"), *args])


def menu():
    print("""
  C A B L E   C O M P U T E
  Share work on your own network.

  1   Try a local demo
  2   Offer this computer as a worker
  3   Pair a worker with this controller
  4   See connected computers
  5   Train one model together
  6   Forget a worker
  7   Compare eight independent models
  8   Live dashboard
  9   Discover nearby helpers
  q   Quit
""")
    while True:
        choice = input("Choose 1-9 or q > ").strip().lower()
        if choice == "q":
            return
        if choice == "1":
            run("demo")
        elif choice == "2":
            print(
                "Use a trusted private network. Keep the next invite out of chats and screenshots."
            )
            flags = []
            if input("Enable GPU if PyTorch is installed? [y/N] ").lower() == "y":
                flags.append("--gpu")
            if input("Accept media if FFmpeg is installed? [y/N] ").lower() == "y":
                flags.append("--media")
            if input("Allow training alongside file jobs? [y/N] ").lower() == "y":
                flags.append("--overlap")
            if (
                input("Announce a temporary label on this private LAN? [y/N] ").lower()
                == "y"
            ):
                flags.append("--announce")
            run("worker", *flags)
        elif choice in ("3", "6"):
            alias = input("Short alias, for example blue > ").strip()
            run("pair" if choice == "3" else "forget", alias)
        elif choice == "4":
            run("status", "--gpu")
        elif choice == "5":
            run("demo", "--cluster", "--device", "auto", "--shards", "auto")
        elif choice == "8":
            run("status", "--dashboard", "--gpu")
        elif choice == "9":
            run("discover")
        elif choice == "7":
            run("demo", "--cluster", "--device", "auto", "--trials", "8")


if __name__ == "__main__":
    try:
        setup()
        if len(sys.argv) > 1:
            raise SystemExit(run(*sys.argv[1:]))
        menu()
    except (KeyboardInterrupt, EOFError):
        print("\nClosed.")
