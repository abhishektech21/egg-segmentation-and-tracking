"""Patch the Google-Drive link of the tracking video into the report and rebuild the PDF.

Usage:
    python src/set_drive_link.py "https://drive.google.com/file/d/<ID>/view?usp=sharing"

The link is saved to report/drive_link.txt; make_report.py reads it on every build,
then build_report.py regenerates report.pdf.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TXT = os.path.join(ROOT, "report", "drive_link.txt")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    link = sys.argv[1].strip()
    with open(TXT, "w") as f:
        f.write(link + "\n")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "make_report.py")])
    subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "build_report.py")])
    print("patched link:", link)


if __name__ == "__main__":
    main()
