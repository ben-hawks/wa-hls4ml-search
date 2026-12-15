"""Target and built bit widths of a design, side by side.

Three numbers describe "the bit width" of a quantized layer, and they differ:

    label    the catalog's bitwidth column: what the design was asked to be
    target   what the model's quantizers allow (sign + integer + fractional bits)
    built    the fixed-point type hls4ml put in the hardware

For a QKeras model target and built agree. For an HGQ2 model hls4ml derives the
built type from the quantizers and the weight values, so built <= target and
depends on the weights. Results carry all three, per layer and summed over the
design, so a surrogate model can be trained on any of them.

    {"layers": [{"name": "dense0", "n_weights": 512, "n_biases": 32,
                 "weight": {"target": {...}, "built": {...}},
                 "bias":   {"target": {...}, "built": {...}},
                 "input":  {"target": {...}, "built": {...}},   # layers with an input quantizer
                 "output": {"target": {...}, "built": {...}},
                 "accum":  {"built": {...}}}, ...],
     "summary": {"weight_target_max": 8, "weight_built_max": 6, ...}}

A width is {"bits": total, "integer": integer bits without the sign, "signed": bool}.
"""

ACTIVATION_SUFFIXES = ("relu", "tanh", "sigmoid", "softmax", "linear", "alpha")


def width(bits, integer, signed):
    return {"bits": int(bits), "integer": int(integer), "signed": bool(signed)}


# ── target: from the Keras model ──────────────────────────────────────────────

def _hgq_width(q):
    """Width an HGQ2 quantizer allows: the widest element of its k, i, f."""
    import numpy as np
    from keras import ops

    k, i, f = (np.asarray(ops.convert_to_numpy(v), dtype=float) for v in q.quantizer.kif)
    bits = np.maximum(k + i + f, 0)
    return width(bits.max(), i.max(), k.max() > 0)


def _qkeras_width(q):
    """Width of a QKeras quantizer; its `integer` excludes the sign already."""
    bits = getattr(q, "bits", None)
    if bits is None:
        return None
    signed = bool(getattr(q, "keep_negative", True)) and not type(q).__name__.endswith(("relu", "sigmoid"))
    return width(bits, getattr(q, "integer", 0) or 0, signed)


def target_from_model(model):
    """{layer name: {"weight": w, "bias": w, "input": w, "output": w, "activation": name,
    "n_weights": n, "n_biases": n}} for the layers of a Keras model that quantize."""
    out = {}
    for layer in model.layers:
        row = {}
        if hasattr(layer, "kq"):                                    # HGQ2
            for key, attr, on in (("weight", "kq", True), ("bias", "bq", True),
                                  ("input", "iq", getattr(layer, "enable_iq", False)),
                                  ("output", "oq", getattr(layer, "enable_oq", False))):
                q = getattr(layer, attr, None) if on else None
                if q is not None:
                    row[key] = _hgq_width(q)
        else:                                                       # QKeras
            for key, attr in (("weight", "kernel_quantizer_internal"), ("bias", "bias_quantizer_internal"),
                              ("output", "quantizer")):
                q = getattr(layer, attr, None)
                w = _qkeras_width(q) if q is not None else None
                if w:
                    row[key] = w
        if not row:
            continue
        act = getattr(layer, "activation", None)
        if isinstance(act, str):
            row["activation"] = act
        elif act is not None:
            row["activation"] = getattr(act, "__name__", None) or type(act).__name__
        kernel, bias = getattr(layer, "kernel", None), getattr(layer, "bias", None)
        if kernel is not None:
            row["n_weights"] = int(_size(kernel))
        if bias is not None:
            row["n_biases"] = int(_size(bias))
        out[layer.name] = row
    return out


def _size(variable):
    n = 1
    for d in variable.shape:
        n *= int(d)
    return n


# ── built: from the hls4ml model ──────────────────────────────────────────────

def _built_width(precision):
    """hls4ml's `integer` counts the sign bit; ours does not."""
    signed = bool(getattr(precision, "signed", True))
    w, i = getattr(precision, "width", None), getattr(precision, "integer", None)
    if w is None:
        return None
    return width(w, (i if i is not None else w) - (1 if signed else 0), signed)


def built_from_hls_model(hls_model):
    """[{"name", "class", "result": w, "accum": w, "weights": {"weight": w, "bias": w}}] in layer order."""
    out = []
    for layer in hls_model.get_layers():
        row = {"name": layer.name, "class": layer.class_name}
        try:
            row["result"] = _built_width(layer.get_output_variable().type.precision)
        except Exception:
            pass
        accum = layer.get_attr("accum_t")
        if accum is not None:
            row["accum"] = _built_width(accum.precision)
        weights = {}
        for key in ("weight", "bias"):
            w = getattr(layer, "weights", {}).get(key)
            if w is not None:
                weights[key] = _built_width(w.type.precision)
        if weights:
            row["weights"] = weights
        out.append(row)
    return out


# ── the two together ──────────────────────────────────────────────────────────

def combine(target, built):
    """Join target_from_model() and built_from_hls_model() on the layer name.

    hls4ml splits a layer's activation into its own node, `<layer>_<activation>`;
    the layer's output is the last node that came from it.
    """
    by_name = {b["name"]: b for b in built}
    inputs = [b for b in built if b["class"] == "Input" and b.get("result")]
    layers = [{"name": b["name"], "class": "Input", "output": {"built": b["result"]}} for b in inputs]
    for name, t in target.items():
        nodes = [by_name[n] for n in [name] + ["%s_%s" % (name, s) for s in ACTIVATION_SUFFIXES]
                 if n in by_name]
        if not nodes:
            continue
        core = nodes[0]
        row = {"name": name, "class": core["class"]}
        for k in ("activation", "n_weights", "n_biases"):
            if t.get(k) is not None:
                row[k] = t[k]
        for key in ("weight", "bias"):
            pair = {}
            if t.get(key):
                pair["target"] = t[key]
            if core.get("weights", {}).get(key):
                pair["built"] = core["weights"][key]
            if pair:
                row[key] = pair
        if t.get("input"):
            row["input"] = {"target": t["input"]}
            if len(inputs) == 1:        # a quantized input is the model input's type
                row["input"]["built"] = inputs[0]["result"]
        out_pair = {}
        if t.get("output"):
            out_pair["target"] = t["output"]
        last = [n for n in nodes if n.get("result")]
        if last:
            out_pair["built"] = last[-1]["result"]
        if out_pair:
            row["output"] = out_pair
        if core.get("accum"):
            row["accum"] = {"built": core["accum"]}
        layers.append(row)
    return {"layers": layers, "summary": summarize(layers)}


def summarize(layers):
    """Design-level numbers: the widest and the weight-count-weighted mean width,
    and the total bits stored, each for target and built."""
    out = {}
    for kind in ("target", "built"):
        w_bits, w_counts, o_bits, total = [], [], [], 0
        for row in layers:
            for key, count_key in (("weight", "n_weights"), ("bias", "n_biases")):
                w = (row.get(key) or {}).get(kind)
                if w and row.get(count_key):
                    total += w["bits"] * row[count_key]
                if w and key == "weight":
                    w_bits.append(w["bits"])
                    w_counts.append(row.get("n_weights", 1))
            o = (row.get("output") or {}).get(kind)
            if o and row.get("class") != "Input":
                o_bits.append(o["bits"])
        if w_bits:
            out["weight_%s_max" % kind] = max(w_bits)
            out["weight_%s_min" % kind] = min(w_bits)
            out["weight_%s_mean" % kind] = round(sum(b * c for b, c in zip(w_bits, w_counts)) / float(sum(w_counts)), 3)
            out["parameter_bits_%s" % kind] = total
        if o_bits:
            out["output_%s_max" % kind] = max(o_bits)
            out["output_%s_min" % kind] = min(o_bits)
    return out
