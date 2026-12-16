"""Build report.pdf from report/report.html using Playwright's headless Chromium."""
import argparse
import os
import sys

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default=os.path.join(ROOT, "report", "report.html"))
    ap.add_argument("--pdf", default=os.path.join(ROOT, "report", "report.pdf"))
    args = ap.parse_args()
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        pg.goto("file://" + os.path.abspath(args.html))
        pg.wait_for_timeout(800)
        pg.pdf(path=args.pdf, format="A4", print_background=True,
               margin=dict(top="14mm", bottom="16mm", left="13mm", right="13mm"),
               display_header_footer=True,
               header_template="<div></div>",
               footer_template=(
                   '<div style="width:100%;font-size:8px;color:#666;text-align:center;'
                   'font-family:Arial,sans-serif;">'
                   'Egg Segmentation &amp; Tracking — CV Intern Task &nbsp;·&nbsp; page '
                   '<span class="pageNumber"></span> / <span class="totalPages"></span></div>'))
        b.close()
    print("wrote", args.pdf)


if __name__ == "__main__":
    main()
