"""Copy Figure 8 for the introduction; preserve dispatch and result plots."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

POSTER = Path(__file__).resolve().parent
PAPER = POSTER.parent / "paper"
SOURCES = {
    "calibration_pv_adoption_net_demand.pdf": (
        "figures/simulations/pv_adoption_growth_monte_carlo_net_load.pdf",
        "sections/06_calibration.tex"
    ),
}


def main():
    records = []
    # Validate every reference before replacing any copied figure.
    for output, (figure, section) in SOURCES.items():
        source = PAPER / figure
        references = re.findall(
            r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",
            (PAPER / section).read_text(encoding="utf-8"),
        )
        if figure.removeprefix("figures/") not in references:
            raise ValueError(f"The current paper no longer references {figure}")
        payload = source.read_bytes()
        if not payload.startswith(b"%PDF-"):
            raise ValueError(f"Not a PDF: {source}")
        records.append({
            "poster_figure": f"figures/{output}",
            "paper_figure": f"paper/{figure}",
            "paper_section": f"paper/{section}",
            "sha256": sha256(payload).hexdigest(),
        })
    (POSTER / "figures").mkdir(exist_ok=True)
    for item in records:
        shutil.copy2(POSTER.parent / item["paper_figure"], POSTER / item["poster_figure"])
    compact = "pv_adoption_inside_legend.pdf" in (POSTER/"main.tex").read_text()
    if compact:
        from compact_pv_adoption import main as build_compact
        build_compact()
    readable = "pv_adoption_readable.pdf" in (POSTER/"main.tex").read_text()
    if readable:
        from readable_pv_adoption import main as build_readable
        build_readable()
    manifest_path = POSTER / "figure_sources.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({
        "synced_at_utc": datetime.now(timezone.utc).isoformat(),
        "pv_adoption_figure_number": 8,
        "pv_adoption_source": {"path": records[0]["paper_figure"], "sha256": records[0]["sha256"]},
        "dispatch_source_manifest": "layout_figure_sources.json",
        "pv_adoption_variant_manifest": "pv_adoption_readable.json" if readable else "pv_adoption_layout.json" if compact else None,
        "displayed_figures": ["figures/pv_adoption_readable.pdf" if readable else "figures/pv_adoption_inside_legend.pdf" if compact else "figures/calibration_pv_adoption_net_demand.pdf",
                              "figures/calibration_dispatch_composition.pdf",
                              "figures/cost_recovery_detail.pdf", "figures/current_net_demand_2col.pdf"],
        "note": "Figure 8 is below the introduction; saved regional reference dispatch is in Calibration. Original-weight results are preserved.",
    })
    manifest.pop("calibration_figure_number", None)
    manifest.pop("calibration_source", None)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("Refreshed Figure 8 source and selected poster layout; no changes to curve data or result plots.")


if __name__ == "__main__":
    main()
