"""Target and built bit widths: the join and the design-level summary, and the
HGQ2 generator's parts that need no Keras."""

import gen_models_hgq2 as gen
from wa_search import bitwidths as bw

W = bw.width


def _design():
    target = {"dense0": {"weight": W(8, 2, True), "bias": W(8, 2, True), "input": W(8, 2, True),
                         "output": W(8, 2, False), "activation": "relu", "n_weights": 32, "n_biases": 8},
              "dense1": {"weight": W(8, 2, True), "bias": W(8, 2, True), "output": W(8, 2, True),
                         "activation": "tanh", "n_weights": 64, "n_biases": 8}}
    built = [{"name": "model_input", "class": "Input", "result": W(8, 2, True)},
             {"name": "dense0", "class": "Dense", "result": W(11, 4, True), "accum": W(14, 3, True),
              "weights": {"weight": W(6, 0, True), "bias": W(2, 32, False)}},
             {"name": "dense0_relu", "class": "Activation", "result": W(7, 2, False)},
             {"name": "dense1", "class": "Dense", "result": W(12, 4, True),
              "weights": {"weight": W(4, 0, True), "bias": W(2, 32, False)}},
             {"name": "dense1_tanh", "class": "Activation", "result": W(8, 2, True)},
             {"name": "dense10", "class": "Dense", "result": W(3, 1, True)}]     # not dense1's node
    return bw.combine(target, built)


def test_layers_carry_target_and_built_side_by_side():
    layers = {l["name"]: l for l in _design()["layers"]}
    d0 = layers["dense0"]
    assert d0["weight"] == {"target": W(8, 2, True), "built": W(6, 0, True)}
    assert d0["input"] == {"target": W(8, 2, True), "built": W(8, 2, True)}
    assert d0["output"] == {"target": W(8, 2, False), "built": W(7, 2, False)}   # the activation node's type
    assert d0["accum"] == {"built": W(14, 3, True)}
    assert layers["dense1"]["output"]["built"] == W(8, 2, True)
    assert "input" not in layers["dense1"] and "dense10" not in layers
    assert layers["model_input"]["output"] == {"built": W(8, 2, True)}


def test_summary_has_both_views():
    s = _design()["summary"]
    assert s["weight_target_max"] == s["weight_target_min"] == 8
    assert (s["weight_built_max"], s["weight_built_min"]) == (6, 4)
    assert s["weight_built_mean"] == round((6 * 32 + 4 * 64) / 96.0, 3)        # weighted by weight count
    assert s["parameter_bits_target"] == 8 * (32 + 8 + 64 + 8)
    assert s["parameter_bits_built"] == 6 * 32 + 2 * 8 + 4 * 64 + 2 * 8
    assert (s["output_target_max"], s["output_built_min"]) == (8, 7)             # the model input is not an output


def test_built_only_design_still_summarizes():
    out = bw.combine({}, [{"name": "in", "class": "Input", "result": W(16, 5, True)}])
    assert out["summary"] == {} and len(out["layers"]) == 1


def test_quantizer_widths_follow_the_catalog_columns():
    # bitwidth 8, weight_int_width 2, activ_int_width 2
    assert gen.quantizer_widths(8, 2, 2, "relu") == ((1, 2, 5), (0, 2, 6))
    assert gen.quantizer_widths(8, 2, 2, "sigmoid")[1] == (0, 2, 6)
    assert gen.quantizer_widths(8, 2, 2, "tanh")[1] == (1, 2, 5)
    for act in ("relu", "tanh", "sigmoid", "softmax"):
        for kif in gen.quantizer_widths(6, 2, 2, act):
            assert sum(kif) == 6


def test_candidates_lines_and_seeds(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("# comment\ndense_2l_0\t16\t32\t8\t6\trelu\ttanh\n\ndense_1l_3\t4\t8\t10\tsigmoid\n")
    assert list(gen.read_candidates(str(f))) == [("dense_2l_0", 16, [32, 8], 6, ["relu", "tanh"]),
                                                 ("dense_1l_3", 4, [8], 10, ["sigmoid"])]
    assert gen.design_seed(0, "dense_1l_3") == gen.design_seed(0, "dense_1l_3")
    assert gen.design_seed(0, "dense_1l_3") != gen.design_seed(0, "dense_1l_4")
    assert gen.design_seed(0, "dense_1l_3") != gen.design_seed(1, "dense_1l_3")
