import warnings
import pickle
import numpy as np

warnings.filterwarnings("ignore")

class DummyObj:
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if "chumpy" in module:
            return DummyObj
        return super().find_class(module, name)

with open("models/smpl/SMPL_NEUTRAL.pkl", "rb") as f:
    smpl = SafeUnpickler(f, encoding="latin1").load()

def to_np(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "toarray"):
        return x.toarray()
    if hasattr(x, "r"):
        return np.asarray(x.r)
    if hasattr(x, "x"):
        return np.asarray(x.x)
    return np.asarray(x)

v_template = to_np(smpl["v_template"])
J_reg = to_np(smpl["J_regressor"])
J_rest = J_reg @ v_template
parents = to_np(smpl["kintree_table"])[0].astype(int)
parents[0] = -1

print("SMPL Loaded! J_rest shape:", J_rest.shape, "| Parents[:8]:", parents[:8])

with open("data/KUL-DT-T_canonical.pkl", "rb") as f:
    data = pickle.load(f)

labels = set()
fps_set = set()
total_walks = 0
sample_trans = None
sample_pose0 = None

for s, walks in data.items():
    for w, item in walks.items():
        total_walks += 1
        labels.add(str(item.get("other")))
        fps_set.add(float(item.get("fps", 0)))
        if sample_trans is None and len(item["trans"]) > 100:
            sample_trans = item["trans"]
            sample_pose0 = item["pose"][0, :3]

print(f"Total Walks: {total_walks} | FPS values: {fps_set} | Labels in 'other': {labels}")
print("Sample trans start -> end:", np.round(sample_trans[0], 3), "->", np.round(sample_trans[-1], 3))
print("Sample root axis-angle [0]:", np.round(sample_pose0, 3))
