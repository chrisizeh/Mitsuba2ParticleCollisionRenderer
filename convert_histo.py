import awkward as ak
import numpy as np
import uproot

source = "../data/histos/ttbar_pu0_hadron_primary_samples/histo_ttbar_pu0_det12_9_primaryTrue_pdg130_211_321_0gev_sample5_max20_0_samples1.root"

with uproot.open(source) as f:
    events = f["hits"].arrays(library="ak")

for event_id, event in enumerate(events):
    hits = event

    output = f"../data/analysis/histo_plotting/histo_event{event_id}.npz"
    np.savez_compressed(
        output,
        xyz=np.column_stack([
            ak.to_numpy(hits[f"position_{axis}"]) for axis in "xyz"
        ]),
        energy=ak.to_numpy(hits["energy"]),
        time=ak.to_numpy(hits["time"]),
        detector=ak.to_numpy(hits["detector"]),
        event_id=np.array([event_id]),
    )
    print(f"Wrote {len(hits['energy'])} hits to {output}")
