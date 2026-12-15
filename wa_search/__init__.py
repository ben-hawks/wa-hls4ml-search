"""Backend-neutral pieces of the search flows.

    wa_search.backends   one class per synthesis tool (Vivado/Vitis, Catapult)
    wa_search.report     the report shape every backend's results are mapped to

The sweep machinery (catalog, job packing, archive) is in slurm/.
"""
