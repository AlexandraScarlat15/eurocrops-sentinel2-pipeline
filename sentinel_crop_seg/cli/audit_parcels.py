"""Audit explicit physical-parcel links, temporal coverage and optional geometry."""
from __future__ import annotations

import argparse
import json

from sentinel_crop_seg.core.auditing.parcel_audit import write_parcel_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Source patch manifest CSV")
    parser.add_argument("--parcel-links", required=True, help="Patch-to-parcel links CSV")
    parser.add_argument("--out-dir", required=True, help="Fresh output directory")
    parser.add_argument("--date-column", default="acquisition_date")
    parser.add_argument("--min-acquisitions", type=int, default=3)
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val"],
        help="Source partitions included in this audit (default: train val)",
    )
    parser.add_argument("--geometry", help="Optional vector layer with parcel keys")
    parser.add_argument("--geometry-id", default="parcel_key")
    parser.add_argument("--geometry-cohort", default="cohort")
    parser.add_argument(
        "--metric-crs", help="Required with --geometry: projected metre CRS, e.g. EPSG:3035"
    )
    args = parser.parse_args()
    summary = write_parcel_audit(
        args.manifest, args.parcel_links, args.out_dir,
        min_acquisitions=args.min_acquisitions, date_column=args.date_column,
        splits=tuple(args.splits), geometry_path=args.geometry,
        geometry_id=args.geometry_id, geometry_cohort=args.geometry_cohort,
        metric_crs=args.metric_crs,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
