#!/usr/bin/env python3
"""Generate the dense models of a sweep as HGQ2 (Keras 3) models.

The HGQ2 counterpart of `gen_models.py --cartesian`: the same designs, with the
same stems, from the same catalog row or candidates file, written as one
<stem>.keras file each plus a designs.json manifest that records what every
design was asked to be. `iter_manager_altera.py prepare OUT_DIR` reads both.

    gen_models_hgq2.py --group demo_1l_20 --out MODELS            # every design of a catalog row
    gen_models_hgq2.py --group 45nm_lhs_4l --candidates FILE --out MODELS
    gen_models_hgq2.py --group demo_1l_20 --out MODELS --start 0 --end 1000

A layer is a QDense with quantized weights, biases and output; the first layer
also quantizes its input. For a catalog bitwidth B, weight integer width W and
activation integer width A (the catalog's weight_int_width / activ_int_width),
as QKeras' quantized_bits(B, W) and quantized_<act>(B, A) define them:

    weights, biases     signed,   W integer bits, B bits in all
    relu, sigmoid out   unsigned, A integer bits, B bits in all
    tanh, input         signed,   A integer bits, B bits in all
    softmax             a QSoftmax after the dense layer, with HGQ2's own widths

Weights are not trained. --weight-init chooses how they are drawn, which
matters because hls4ml sizes the hardware from the weight values:

    glorot       Keras' default: small weights, so narrower hardware than B
    full_range   uniform over the whole range the quantizer can hold, so the
                 hardware weight width equals B
"""

import argparse
import json
import os
import sys
import zlib

REPO = os.path.dirname(os.path.abspath(__file__))
if __package__ in (None, ""):
    sys.path.insert(0, REPO)

from slurm import defaults_config as defaults  # noqa: E402
from slurm.sweeplib.enumerate_space import enumerate_designs  # noqa: E402
from slurm.sweeplib.sweep_spec import load_catalog  # noqa: E402

WEIGHT_INITS = ("glorot", "full_range")
MANIFEST = "designs.json"


def read_candidates(path):
    """Yield (stem, input_size, layer_sizes, bitwidth, activations) from a candidates file."""
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            n = (len(parts) - 3) // 2
            if len(parts) != 3 + 2 * n or n < 1:
                raise ValueError("%s: cannot read candidates line %r" % (path, line.strip()))
            yield (parts[0], int(parts[1]), [int(s) for s in parts[2:2 + n]],
                   int(parts[2 + n]), parts[3 + n:])


def design_seed(seed, stem):
    """A seed per design that does not depend on which other designs are generated."""
    return (seed + zlib.crc32(stem.encode())) % (2 ** 31)


def quantizer_widths(bitwidth, weight_int, activ_int, activation):
    """(k, i, f) for the weights and for the output of a layer with this activation."""
    weight = (1, weight_int, bitwidth - 1 - weight_int)
    if activation in ("relu", "sigmoid"):
        output = (0, activ_int, bitwidth - activ_int)
    else:
        output = (1, activ_int, bitwidth - 1 - activ_int)
    return weight, output


def build_model(input_size, layer_sizes, activations, bitwidth, weight_int, activ_int,
                weight_init="glorot", seed=0):
    import keras
    from hgq.config import LayerConfigScope, QuantizerConfig
    from hgq.layers import QDense, QSoftmax

    keras.utils.set_random_seed(seed)

    def conf(kif, place):
        k, i, f = kif
        return QuantizerConfig(q_type="kif", place=place, k0=k, i0=i, f0=f,
                               overflow_mode="SAT", round_mode="RND")

    def initializer(kif):
        if weight_init == "glorot":
            return None
        k, i, f = kif
        top = 2.0 ** i - 2.0 ** -f          # largest value the quantizer holds
        return keras.initializers.RandomUniform(-(2.0 ** i) if k else 0.0, top)

    with LayerConfigScope(enable_ebops=False):
        inputs = keras.Input((input_size,), name="model_input")
        x = inputs
        for n, (size, act) in enumerate(zip(layer_sizes, activations)):
            weight, output = quantizer_widths(bitwidth, weight_int, activ_int, act)
            kwargs = {"kq_conf": conf(weight, "weight"), "bq_conf": conf(weight, "bias"),
                      "enable_oq": True, "oq_conf": conf(output, "datalane"),
                      "enable_iq": n == 0, "name": "dense%d" % n}
            if n == 0:
                kwargs["iq_conf"] = conf((1, activ_int, bitwidth - 1 - activ_int), "datalane")
            init = initializer(weight)
            if init is not None:
                kwargs["kernel_initializer"] = init
                kwargs["bias_initializer"] = initializer(weight)
            if act == "softmax":
                x = QDense(size, **kwargs)(x)
                x = QSoftmax(name="dense%d_softmax_out" % n)(x)
            else:
                x = QDense(size, activation=act, **kwargs)(x)
        return keras.Model(inputs, x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True, help="row of the sweep catalog")
    ap.add_argument("--catalog", default=os.path.join(REPO, "slurm", "sweeps.tsv"))
    ap.add_argument("--candidates", help="candidates file listing the designs, instead of every design of the row")
    ap.add_argument("--out", required=True, help="folder for <stem>.keras and designs.json")
    ap.add_argument("--start", type=int, default=0, help="first design to write (position in the listing)")
    ap.add_argument("--end", type=int, default=None, help="one past the last design to write")
    ap.add_argument("--weight-init", choices=WEIGHT_INITS, default=defaults.get("altera", "weight_init"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="say what would be written; needs no Keras")
    args = ap.parse_args(argv)

    specs = load_catalog(args.catalog)
    if args.group not in specs:
        sys.exit("gen_models_hgq2: no group %r in %s" % (args.group, args.catalog))
    spec = specs[args.group]
    designs = list(read_candidates(args.candidates) if args.candidates else enumerate_designs(spec))
    chosen = designs[args.start:args.end]
    if args.dry_run:
        layers = sorted({len(d[2]) for d in chosen})
        print("%d design(s) of group %s%s: %s layer(s), bitwidths %s, activations %s"
              % (len(chosen), args.group, " from " + os.path.basename(args.candidates) if args.candidates else "",
                 "/".join(str(n) for n in layers), ",".join(str(b) for b in sorted({d[3] for d in chosen})),
                 ",".join(sorted({a for d in chosen for a in d[4]}))))
        print("weights: %s, seed %d; integer bits: weights %d, activations %d"
              % (args.weight_init, args.seed, spec.weight_int_width, spec.activ_int_width))
        print("would write %d <stem>.keras file(s) and designs.json to %s" % (len(chosen), args.out))
        return

    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import hgq
    import keras

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, MANIFEST)
    manifest = {"designs": {}}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    manifest.update({"generator": "gen_models_hgq2.py", "framework": "hgq2 " + getattr(hgq, "__version__", "?"),
                     "keras": keras.__version__, "group": args.group,
                     "candidates": os.path.basename(args.candidates) if args.candidates else None})
    n_new = 0
    for stem, input_size, sizes, bitwidth, acts in chosen:
        seed = design_seed(args.seed, stem)
        entry = {"input_size": input_size, "layer_sizes": list(sizes), "activations": list(acts),
                 "bitwidth": bitwidth, "weight_int_width": spec.weight_int_width,
                 "activ_int_width": spec.activ_int_width, "weight_init": args.weight_init, "seed": seed}
        path = os.path.join(args.out, stem + ".keras")
        if manifest["designs"].get(stem) == entry and os.path.exists(path):
            continue
        model = build_model(input_size, sizes, acts, bitwidth, spec.weight_int_width,
                            spec.activ_int_width, args.weight_init, seed)
        model.save(path)
        manifest["designs"][stem] = entry
        n_new += 1
        keras.backend.clear_session()
    with open(manifest_path + ".part", "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(manifest_path + ".part", manifest_path)
    print("wrote %d model(s) (%d already there) to %s" % (n_new, len(chosen) - n_new, args.out))


if __name__ == "__main__":
    main()
