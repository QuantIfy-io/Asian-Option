#!/usr/bin/env python3
"""Refresh data/energy_spots.parquet from live FRED (Yahoo fallback).

Run locally before pushing to QuantIfy-io when you want newer history:

    python refresh_market_data.py
"""
from __future__ import annotations

from market_data import PARQUET_PATH, fetch_all_products, save_series_parquet


def main() -> None:
    series, status = fetch_all_products(prefer_parquet=False)
    path = save_series_parquet(series)
    print(f"Wrote {path} ({path.stat().st_size / 1024:.1f} KB)")
    for pid, st in status.items():
        print(f"  {pid}: {st}")


if __name__ == "__main__":
    main()
