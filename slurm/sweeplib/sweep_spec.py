"""Single in-memory representation of a design-space sweep group.

A Spec is whatever `gen_models.cartesian_exec` actually reads: an input size
range, a per-layer size range, a bitwidth list and an activation mask. Those
four fields alone determine the `dense_{N}l_{idx}` stem of every design in the
group (see enumerate_space.py), so they are the only things a sweep definition
is allowed to carry across the JSON -> TSV migration.

Two loaders produce the same Spec:

  spec_from_json(path)      legacy configs/model_sweeps/*.json
  spec_from_row(row)        a row of slurm/sweeps.tsv

and `to_gen_model_config()` renders a Spec back to the dict that
`iter_manager_catapult.py --gen_model_config_json` expects, so the new catalog
drives the unmodified generator.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

if __package__ in (None, ""):  # run as a file: make the repo root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from slurm import targets  # noqa: E402

# Fixed order that gen_models._active_activations() filters — NOT alphabetical,
# and NOT the ["relu", "sigmoid", "tanh"] order the LHS samplers use. Changing
# it renumbers every stem.
ACTIVATION_NAMES = ["relu", "tanh", "sigmoid", "softmax"]

# Flow-config keys each Catapult target fixes (its library and startup script).
# The targets are in slurm/targets.json, the startup paths in slurm/site.json.
TECHS = {name: targets.flow_overrides(name) for name in targets.names(backend="catapult")}


@dataclass
class Spec:
    group: str
    tech: str
    input_range: Tuple[int, int]
    layers: List[Tuple[int, int]]
    bitwidths: List[int]
    activations: List[str]
    rf: List[int] = field(default_factory=lambda: [16])
    mode: str = "cartesian"
    candidates: Optional[str] = None
    weight_int_width: int = 2
    activ_int_width: int = 2
    # Basename (without 'config_' / '.json') of the model-sweep JSON this row
    # replaces. It is the key slurm/tests/check_design_space.py joins on, and the
    # audit trail from the catalog back to the archived runs.
    legacy: Optional[str] = None
    notes: str = ""

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def activation_mask(self) -> List[int]:
        return [1 if n in self.activations else 0 for n in ACTIVATION_NAMES]

    def to_gen_model_config(self) -> dict:
        """Render back to the schema gen_models.cartesian_exec consumes."""
        return {
            "input_lb": self.input_range[0],
            "input_ub": self.input_range[1],
            "layers": [{"size_lb": lb, "size_ub": ub} for lb, ub in self.layers],
            "bitwidths": list(self.bitwidths),
            "weight_int_width": self.weight_int_width,
            "activ_int_width": self.activ_int_width,
            "probs": {"activations": self.activation_mask()},
        }

    def flow_overrides(self, rf: int) -> dict:
        """The 3 keys that used to be baked into 8 separate flow-config files."""
        if self.tech not in TECHS:
            raise KeyError("%s: target %r is not a Catapult target" % (self.group, self.tech))
        return {"default_reuse_factor": int(rf), **TECHS[self.tech]}


def dense_sizes(lb: int, ub: int) -> List[int]:
    """Mirror of gen_models._dense_sizes()."""
    return [2 ** i for i in range(0, 20) if lb <= 2 ** i <= ub]


def spec_from_json(path: str, group: Optional[str] = None, tech: str = "nangate45") -> Spec:
    """Load a legacy configs/model_sweeps/*.json 'general mode' sweep."""
    with open(path) as f:
        cfg = json.load(f)

    if "layers" not in cfg:
        raise ValueError(f"{path}: legacy random-sampling schema, not a cartesian sweep")

    if "bitwidths" in cfg:
        bitwidths = list(cfg["bitwidths"])
    else:
        bitwidths = list(range(cfg["bitwidth_lb"], cfg["bitwidth_ub"] + 1, 2))

    activations = [
        name for name, p in zip(ACTIVATION_NAMES, cfg["probs"]["activations"]) if p > 0
    ]

    return Spec(
        group=group or os.path.basename(path)[len("config_") : -len(".json")],
        tech=tech,
        input_range=(cfg["input_lb"], cfg["input_ub"]),
        layers=[(l["size_lb"], l["size_ub"]) for l in cfg["layers"]],
        bitwidths=bitwidths,
        activations=activations,
        weight_int_width=cfg.get("weight_int_width", 1),
        activ_int_width=cfg.get("activ_int_width", 1),
    )


def _parse_range(text: str) -> Tuple[int, int]:
    lb, _, ub = text.partition("-")
    return int(lb), int(ub)


def _parse_int_list(text: str) -> List[int]:
    return [int(x) for x in text.split(",") if x]


def spec_from_row(row: dict) -> Spec:
    """Build a Spec from one parsed slurm/sweeps.tsv row.

    `layers` is a comma-separated list of per-layer size ranges, one entry per
    dense layer: "4-32,4-32,64-64" is the 3-layer sz64-l3 group. A single column
    keeps the 10-layer LHS rows on one line.
    """
    layers = [_parse_range(cell) for cell in row["layers"].split(",") if cell]
    if not layers:
        raise ValueError(f"{row['group']}: empty layers column")

    return Spec(
        group=row["group"],
        tech=row["tech"],
        input_range=_parse_range(row["input"]),
        layers=layers,
        bitwidths=_parse_int_list(row["bitwidths"]),
        activations=[a for a in row["acts"].split(",") if a],
        rf=_parse_int_list(row["rf"]),
        mode=row.get("mode", "cartesian"),
        candidates=_optional(row.get("candidates")),
        legacy=_optional(row.get("legacy")),
        notes=row.get("notes", ""),
    )


def _optional(cell):
    """'' and '-' both mean 'not set' in the TSV."""
    return cell if cell not in (None, "", "-") else None


def load_catalog(path: str) -> dict:
    """Parse slurm/sweeps.tsv into {group: Spec}.

    '#' lines are comments; the one whose first tab-separated field is 'group'
    is the column header, so the file can carry a prose preamble above it.
    """
    specs = {}
    with open(path) as f:
        header = None
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("#"):
                fields = [h.strip() for h in line.lstrip("#").split("\t")]
                if fields and fields[0] == "group":
                    header = fields
                continue
            if header is None:
                raise ValueError(f"{path}: data row before the '#group' header line")
            cells = line.split("\t")
            cells += [""] * (len(header) - len(cells))
            row = dict(zip(header, (c.strip() for c in cells)))
            specs[row["group"]] = spec_from_row(row)
    return specs


def main(argv=None):
    """Shell access to one catalog row, for slurm/sweep.sh.

        sweep_spec.py GROUP check          exit 1, naming the known groups, if GROUP is not one
        sweep_spec.py GROUP summary        the row on one line
        sweep_spec.py GROUP field NAME     one field (rf and candidates as the shell wants them)
        sweep_spec.py GROUP gen-config OUT write the model-generator config JSON
        sweep_spec.py GROUP flow-sets RF   the --flow-set arguments for one reuse factor
    """
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group")
    ap.add_argument("command", choices=["check", "summary", "field", "gen-config", "flow-sets"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--catalog", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweeps.tsv"))
    args = ap.parse_args(argv)
    if args.command in ("field", "gen-config", "flow-sets") and args.arg is None:
        ap.error("%s needs an argument" % args.command)

    catalog = load_catalog(args.catalog)
    if args.group not in catalog:
        sys.exit("unknown group '%s'; known: %s" % (args.group, ", ".join(sorted(catalog))))
    spec = catalog[args.group]

    if args.command == "summary":
        print("%s  tech=%s  input=%d-%d  layers=%s  bw=%s  acts=%s  rf=%s  mode=%s" % (
            spec.group, spec.tech, spec.input_range[0], spec.input_range[1],
            ",".join("%d-%d" % r for r in spec.layers),
            ",".join(str(b) for b in spec.bitwidths),
            ",".join(spec.activations),
            ",".join(str(x) for x in spec.rf), spec.mode))
    elif args.command == "field":
        if args.arg == "rf":
            print(",".join(str(x) for x in spec.rf))
        elif args.arg == "candidates":
            print(spec.candidates or "")
        else:
            print(getattr(spec, args.arg))
    elif args.command == "gen-config":
        with open(args.arg, "w") as f:
            json.dump(spec.to_gen_model_config(), f, indent=4)
    elif args.command == "flow-sets":
        print(" ".join("--flow-set %s=%s" % kv for kv in spec.flow_overrides(int(args.arg)).items()))


if __name__ == "__main__":
    main()
