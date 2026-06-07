"""Daily Report Generator.

Generates comprehensive swing trading reports in CSV, Excel, and HTML formats.
Includes top opportunities across all strategy categories.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from config.settings import REPORT_DIR
from utils.helpers import ensure_dirs
from utils.logger import get_logger

logger = get_logger("report_generator")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NSE Swing Engine — Daily Report {date}</title>
<style>
  body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
         margin: 20px; background: #1a1a2e; color: #e0e0e0; }}
  h1 {{ color: #00d4ff; border-bottom: 2px solid #00d4ff; padding-bottom: 10px; }}
  h2 {{ color: #00ff88; margin-top: 30px; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
  th {{ background: #16213e; color: #00d4ff; padding: 10px; text-align: left;
       border: 1px solid #0f3460; }}
  td {{ padding: 8px 10px; border: 1px solid #0f3460; }}
  tr:nth-child(even) {{ background: #16213e; }}
  tr:hover {{ background: #1a1a4e; }}
  .strong-buy {{ color: #00ff88; font-weight: bold; }}
  .buy {{ color: #88ff00; }}
  .watchlist {{ color: #ffaa00; }}
  .avoid {{ color: #ff4444; }}
  .score {{ text-align: right; }}
  .footer {{ margin-top: 40px; color: #666; font-size: 12px;
            border-top: 1px solid #333; padding-top: 10px; }}
</style>
</head>
<body>
<h1>NSE Swing Engine — Daily Report</h1>
<p>Generated: {date} | Total Signals: {total_signals}</p>

{sections}

<div class="footer">
  NSE Swing Engine — Institutional-Grade Swing Trading Platform<br>
  This report is for informational purposes only. Not financial advice.
</div>
</body>
</html>"""


def _signal_class(signal: str) -> str:
    """Map signal label to CSS class."""
    mapping = {
        "STRONG BUY": "strong-buy",
        "BUY": "buy",
        "WATCHLIST": "watchlist",
        "AVOID": "avoid",
    }
    return mapping.get(signal, "")


def _df_to_html_table(df: pd.DataFrame, columns: list[str]) -> str:
    """Convert a DataFrame to an HTML table string."""
    available = [c for c in columns if c in df.columns]
    if not available or df.empty:
        return "<p>No opportunities found.</p>"

    rows = []
    for _, row in df[available].iterrows():
        cells = []
        for col in available:
            val = row[col]
            css = ""
            if col == "signal":
                css = f' class="{_signal_class(str(val))}"'
            elif col in ("final_score", "strategy_score", "ml_probability"):
                css = ' class="score"'
                if isinstance(val, float):
                    val = f"{val:.2f}"
            cells.append(f"<td{css}>{val}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")

    header = "".join(f"<th>{c}</th>" for c in available)
    body = "\n".join(rows)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def generate_report(
    ranked_df: pd.DataFrame,
    output_dir: Path = REPORT_DIR,
    top_n: int = 10,
) -> dict[str, Path]:
    """Generate a full daily report in CSV, Excel, and HTML.

    Parameters
    ----------
    ranked_df : DataFrame from ranking_model.rank_opportunities()
    output_dir : directory to save reports
    top_n : number of top opportunities per category

    Returns dict mapping format → output path.
    """
    ensure_dirs(output_dir)
    date_str = datetime.now().strftime("%Y-%m-%d")
    paths: dict[str, Path] = {}

    if ranked_df.empty:
        logger.warning("No data to generate report")
        return paths

    display_cols = [
        "final_rank",
        "symbol",
        "strategy",
        "signal",
        "final_score",
        "entry",
        "stop",
        "target",
        "r_multiple",
        "ml_probability",
        "strategy_score",
        "quality_score",
        "risk_reward_score",
        "smart_money_score",
    ]

    # ── CSV ───────────────────────────────────────────────────────────
    csv_path = output_dir / f"daily_report_{date_str}.csv"
    ranked_df.to_csv(csv_path, index=False)
    paths["csv"] = csv_path

    # ── Excel ─────────────────────────────────────────────────────────
    xlsx_path = output_dir / f"daily_report_{date_str}.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        ranked_df.to_excel(writer, sheet_name="All Signals", index=False)

        for strategy in ranked_df["strategy"].unique():
            subset = ranked_df[ranked_df["strategy"] == strategy].head(top_n)
            sheet_name = strategy[:31]  # Excel sheet name limit
            subset.to_excel(writer, sheet_name=sheet_name, index=False)

    paths["xlsx"] = xlsx_path

    # ── HTML ──────────────────────────────────────────────────────────
    sections = []

    # Top 10 Overall
    top_overall = ranked_df.head(top_n)
    sections.append(
        f"<h2>Top {top_n} Swing Trades</h2>"
        + _df_to_html_table(top_overall, display_cols)
    )

    # Per-strategy sections
    strategy_labels = {
        "PULLBACK": "Top Pullbacks",
        "RS_LEADER": "Top RS Leaders",
        "VCP": "Top VCP Candidates",
        "OI_LEADER": "Top OI Opportunities",
        "INSTITUTIONAL_BREAKOUT": "Top Institutional Breakouts",
    }

    for strat_name, section_title in strategy_labels.items():
        subset = ranked_df[ranked_df["strategy"] == strat_name].head(top_n)
        sections.append(
            f"<h2>{section_title}</h2>" + _df_to_html_table(subset, display_cols)
        )

    html_content = HTML_TEMPLATE.format(
        date=date_str,
        total_signals=len(ranked_df),
        sections="\n".join(sections),
    )
    html_path = output_dir / f"daily_report_{date_str}.html"
    html_path.write_text(html_content)
    paths["html"] = html_path

    logger.info(
        "Reports generated: CSV=%s, XLSX=%s, HTML=%s",
        csv_path,
        xlsx_path,
        html_path,
    )
    return paths


def print_summary(ranked_df: pd.DataFrame, top_n: int = 10) -> None:
    """Print a console summary of the report."""
    if ranked_df.empty:
        print("\nNo opportunities found.\n")
        return

    print(f"\n{'=' * 100}")
    print("  NSE SWING ENGINE - DAILY REPORT SUMMARY")
    print(f"{'=' * 100}")
    print(f"\n  Total Signals: {len(ranked_df)}")

    for strategy in ranked_df["strategy"].unique():
        count = len(ranked_df[ranked_df["strategy"] == strategy])
        print(f"  {strategy}: {count} signals")

    print(f"\n  Top {top_n} Opportunities:")
    cols = ["symbol", "strategy", "signal", "final_score", "entry", "stop", "target"]
    available = [c for c in cols if c in ranked_df.columns]
    print(ranked_df.head(top_n)[available].to_string(index=False))
    print(f"{'=' * 100}\n")


# ── CLI ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from ranking_model import rank_opportunities
    from scanner import scan_market

    results = scan_market()
    ranked = rank_opportunities(results)
    print_summary(ranked)
    paths = generate_report(ranked)
    for fmt, path in paths.items():
        print(f"{fmt}: {path}")
